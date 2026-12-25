#!/usr/bin/env python3
"""Gate 1 Exp 1c: Full TAUR-Lab/MuSR team_allocation benchmark (n=250).

Completes ALL 756 official MuSR stories (OP 256 + MM 250 + TA 250)!
Zero-leakage split: dev = 0..15 (n=16), test = 16..249 (n=234, 234 unique narratives).
Reuses the exact same calibrated 3-way A/B/C probes + zero-leakage null-passage A/B
centering over skill suitability (person, role) and teammate synergy (p1, p2).
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load as lm_load
from mlx_lm.sample_utils import make_sampler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_musr_gate0 import (
    CACHE_DIR,
    EMB06B,
    LETTERS,
    QWEN17B,
    RESULTS_DIR,
    _softmax_np,
    bootstrap_ci,
    exact_mcnemar_p,
    format_chat_prompt,
    get_single_token_id,
    load_musr_rows,
    load_or_init_json,
    make_mc_prompt,
    next_token_logits,
    next_token_probs,
    parse_mc_answer,
    save_json,
    split_paragraphs,
)
from repro.v2_musr_gate1 import cluster_bootstrap_acc_and_paired_p
from temporal_softbus import (
    TeamAllocationPotential,
    hard_sat_team_allocation,
    solve_team_allocation_soft_energy,
)


def parse_ta_choice(choice_str: str) -> Dict[str, str]:
    """Parse 'Role1: PersonA, Role2: PersonB and PersonC' -> {person: role}."""
    assign: Dict[str, str] = {}
    for seg in choice_str.split(","):
        role, rhs = seg.split(":", 1)
        role = role.strip()
        people = [p.strip() for p in re.split(r"\band\b|&", rhs) if p.strip()]
        for p in people:
            assign[p] = role
    return assign


def _make_skill_prompt(story: str, person: str, role: str) -> str:
    return (
        f"Story:\n{story}\n\n"
        f"Question: Based ONLY on the story, how well suited is {person} for the task '{role}'?\n"
        f"A) Clearly GOOD / skilled / eager / well-suited for '{role}'\n"
        f"B) Clearly POOR / bad / inexperienced / uncomfortable / unsuited for '{role}'\n"
        f"C) NEUTRAL / not clearly specified for '{role}'\n"
        f"Output ONLY the single capital letter (A, B, or C):"
    )


def _make_pair_prompt(story: str, p1: str, p2: str) -> str:
    return (
        f"Story:\n{story}\n\n"
        f"Question: Based ONLY on the story, how well do {p1} and {p2} work together as teammates?\n"
        f"A) Clearly WORK WELL together (good teamwork, friendly, complementary)\n"
        f"B) Clearly CLASH or work POORLY together (dislike, conflict, distract, bad chemistry)\n"
        f"C) NEUTRAL / not clearly stated how they work together\n"
        f"Output ONLY the single capital letter (A, B, or C):"
    )


def compute_ta_null_shifts(model: Any, tok: Any, cand_map: Dict[str, int]) -> Dict[str, float]:
    sys_abc = "You are a careful team-allocation evidence extractor. Output ONLY ONE single capital letter (A, B, or C)."
    abc_ids = [cand_map["A"], cand_map["B"], cand_map["C"]]
    null_story = "Alex, Mia, and Olivia met briefly in the office before lunch."
    lg_s = next_token_logits(model, tok, format_chat_prompt(tok, _make_skill_prompt(null_story, "Alex", "Coordinator"), sys_abc), ["A", "B", "C"], abc_ids)
    lg_p = next_token_logits(model, tok, format_chat_prompt(tok, _make_pair_prompt(null_story, "Alex", "Mia"), sys_abc), ["A", "B", "C"], abc_ids)
    return {"skill": float(0.5 * (lg_s[0] - lg_s[1])), "pair": float(0.5 * (lg_p[0] - lg_p[1]))}


def extract_ta_item(
    model: Any,
    tok: Any,
    row: Dict[str, Any],
    cand_map: Dict[str, int],
    shifts: Dict[str, float],
) -> Dict[str, Any]:
    parsed_choices = [parse_ta_choice(c) for c in row["choices"]]
    people = sorted(parsed_choices[0].keys())
    roles = sorted(set(parsed_choices[0].values()))
    abc_ids = [cand_map["A"], cand_map["B"], cand_map["C"]]
    sys_abc = "You are a careful team-allocation evidence extractor. Output ONLY ONE single capital letter (A, B, or C)."
    story = row["narrative"]

    t0 = time.perf_counter()
    skill_probs: Dict[str, List[float]] = {}
    for p in people:
        for r in roles:
            lg = next_token_logits(model, tok, format_chat_prompt(tok, _make_skill_prompt(story, p, r), sys_abc), ["A", "B", "C"], abc_ids)
            sh = shifts["skill"]
            pr = _softmax_np(np.array([lg[0] - sh, lg[1] + sh, lg[2]], dtype=np.float32))
            skill_probs[f"{p}||{r}"] = [float(pr[1]), float(pr[0]), float(pr[2])]  # (p_poor, p_good, p_neutral)

    pair_probs: Dict[str, List[float]] = {}
    for p1, p2 in combinations(people, 2):
        lg = next_token_logits(model, tok, format_chat_prompt(tok, _make_pair_prompt(story, p1, p2), sys_abc), ["A", "B", "C"], abc_ids)
        sh = shifts["pair"]
        pr = _softmax_np(np.array([lg[0] - sh, lg[1] + sh, lg[2]], dtype=np.float32))
        pair_probs[f"{p1}||{p2}"] = [float(pr[1]), float(pr[0]), float(pr[2])]  # (p_clash, p_syn, p_neutral)

    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    return {
        "people": people,
        "roles": roles,
        "choices": parsed_choices,
        "raw_choices": row["choices"],
        "answer_index": row["answer_index"],
        "extract_ms": elapsed_ms,
        "skill_probs": skill_probs,
        "pair_probs": pair_probs,
    }


def retrieve_ta_rag(rows: List[Dict[str, Any]], rag_cache: Dict[str, Any], k: int = 3) -> Dict[str, Any]:
    need = [i for i in range(16, len(rows)) if str(i) not in rag_cache]
    if not need:
        return rag_cache
    from mlx_lm.models.qwen3 import Model as Qwen3Model, ModelArgs as Qwen3Args
    from transformers import AutoTokenizer

    print(f"=== Loading Qwen3-Embedding-0.6B for TA RAG ({len(need)} items) ===", flush=True)
    cfg = json.load((Path(EMB06B) / "config.json").open())
    wrapper = Qwen3Model(Qwen3Args.from_dict(cfg))
    emb_bb = wrapper.model
    emb_bb.load_weights(list(mx.load(str(Path(EMB06B) / "model.safetensors")).items()), strict=True)
    emb_tok = AutoTokenizer.from_pretrained(EMB06B)

    def enc(t: str) -> np.ndarray:
        ids = mx.array([emb_tok.encode(t)[:384]], dtype=mx.int32)
        h = emb_bb(ids)[:, -1, :].astype(mx.float32)
        h = h / (mx.sqrt(mx.sum(h * h, axis=-1, keepdims=True)) + 1e-8)
        mx.eval(h)
        return np.array(h[0], dtype=np.float32)

    for j, idx in enumerate(need):
        row = rows[idx]
        t0 = time.perf_counter()
        paras = split_paragraphs(row["narrative"])
        vecs = np.stack([enc(p) for p in paras], axis=0)
        qv = enc(f"{row['question']} Options: {'; '.join(row['choices'])}")
        top_ids = sorted(np.argsort(-(vecs @ qv))[:k].tolist())
        rag_cache[str(idx)] = {
            "context": "\n\n".join(paras[p_i] for p_i in top_ids),
            "retrieval_ms": 1000.0 * (time.perf_counter() - t0),
        }
        if (j + 1) % 50 == 0 or j + 1 == len(need):
            print(f"  [TA RAG] +{j + 1}/{len(need)}", flush=True)
    del wrapper, emb_bb, emb_tok
    mx.clear_cache()
    gc.collect()
    return rag_cache


def main() -> None:
    rows = load_musr_rows("team_allocation.csv")
    n = len(rows)
    # Verify parsing across all 250 rows
    for i, r in enumerate(rows):
        ps = [parse_ta_choice(c) for c in r["choices"]]
        assert len(ps) == 3 and all(len(d) == 3 for d in ps), f"Bad TA row {i}: {r['choices']}"
    print(f"[OK] Parsed {n}/{n} team_allocation rows (0 failures)", flush=True)

    ir_p = CACHE_DIR / "musr_ta_softir_250.json"
    rag_p = CACHE_DIR / "musr_ta_rag_full.json"
    base_p = CACHE_DIR / "musr_ta_baselines_full.json"
    ir_cache = load_or_init_json(ir_p)
    rag_cache = load_or_init_json(rag_p)
    base_cache = load_or_init_json(base_p)

    rag_cache = retrieve_ta_rag(rows, rag_cache, k=3)
    save_json(rag_p, rag_cache)

    ir_miss = [i for i in range(n) if str(i) not in ir_cache]
    base_miss = [
        i for i in range(16, n)
        if not all(m in base_cache.get(str(i), {}) for m in ("direct", "rag_top3", "cot"))
    ]

    if ir_miss or base_miss:
        print(f"=== Loading Qwen3-1.7B (TA ir_miss={len(ir_miss)}, base_miss={len(base_miss)}) ===", flush=True)
        model, tok = lm_load(QWEN17B)
        cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D"]}
        shifts = compute_ta_null_shifts(model, tok, cand_map)
        print("  Null A/B shifts:", {k: round(v, 4) for k, v in shifts.items()}, flush=True)
        greedy = make_sampler(temp=0.0)

        t0 = time.perf_counter()
        for j, idx in enumerate(ir_miss):
            ir_cache[str(idx)] = extract_ta_item(model, tok, rows[idx], cand_map, shifts)
            if (j + 1) % 25 == 0 or j + 1 == len(ir_miss):
                save_json(ir_p, ir_cache)
                print(f"  [TA Soft-IR] +{j + 1}/{len(ir_miss)} ({len(ir_cache)}/{n}, {time.perf_counter()-t0:.1f}s)", flush=True)

        t0 = time.perf_counter()
        for j, idx in enumerate(base_miss):
            key = str(idx)
            entry = base_cache.get(key, {})
            row = rows[idx]
            opts = ["A", "B", "C"]
            cids = [cand_map[l] for l in opts]

            if "direct" not in entry:
                pr = format_chat_prompt(tok, make_mc_prompt(row["narrative"], row["question"], row["choices"], cot=False))
                ts = time.perf_counter()
                probs = next_token_probs(model, tok, pr, opts, cids)
                entry["direct"] = {"pred": max(range(3), key=lambda k: probs[opts[k]]), "ms": 1000.0 * (time.perf_counter() - ts)}

            if "rag_top3" not in entry:
                ri = rag_cache[key]
                pr = format_chat_prompt(tok, make_mc_prompt(ri["context"], row["question"], row["choices"], cot=False))
                ts = time.perf_counter()
                probs = next_token_probs(model, tok, pr, opts, cids)
                entry["rag_top3"] = {"pred": max(range(3), key=lambda k: probs[opts[k]]), "ms": ri["retrieval_ms"] + 1000.0 * (time.perf_counter() - ts)}

            if "cot" not in entry:
                pr = format_chat_prompt(tok, make_mc_prompt(row["narrative"], row["question"], row["choices"], cot=True))
                ts = time.perf_counter()
                gen = generate(model, tok, prompt=pr, max_tokens=320, sampler=greedy, verbose=False)
                ms = 1000.0 * (time.perf_counter() - ts)
                parsed = parse_mc_answer(gen, 3)
                fb = parsed is None
                if parsed is None:
                    parsed = entry["direct"]["pred"]
                trunc = len(tok.encode(gen, add_special_tokens=False)) >= 316
                entry["cot"] = {"pred": int(parsed), "ms": ms, "fallback": bool(fb), "truncated": bool(trunc)}

            base_cache[key] = entry
            if (j + 1) % 25 == 0 or j + 1 == len(base_miss):
                save_json(base_p, base_cache)
                print(f"  [TA Baselines] +{j + 1}/{len(base_miss)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        del model, tok
        mx.clear_cache()
        gc.collect()

    # Dev-only calibration (dev = 0..15)
    dev_pots = [TeamAllocationPotential.from_dict(ir_cache[str(i)]) for i in range(16)]
    dev_golds = [ir_cache[str(i)]["answer_index"] for i in range(16)]
    best_acc, best_cfg = -1, {}
    for lam_syn in (0.5, 1.0, 1.5, 2.5):
        for lam_skill in (0.5, 1.0, 1.5):
            for pcb in (0.0, 0.5, 1.0):
                acc = sum(int(solve_team_allocation_soft_energy(p, lam_syn=lam_syn, lam_skill=lam_skill, pair_conflict_boost=pcb)[0] == g) for p, g in zip(dev_pots, dev_golds))
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = {"lam_syn": lam_syn, "lam_skill": lam_skill, "pair_conflict_boost": pcb}

    test_idx = list(range(16, n))
    test_pots = [TeamAllocationPotential.from_dict(ir_cache[str(i)]) for i in test_idx]
    golds = [ir_cache[str(i)]["answer_index"] for i in test_idx]

    t0 = time.perf_counter()
    soft_def = [solve_team_allocation_soft_energy(p)[0] for p in test_pots]
    def_ms = 1000.0 * (time.perf_counter() - t0) / len(test_pots)
    t0 = time.perf_counter()
    soft_cal = [solve_team_allocation_soft_energy(p, **best_cfg)[0] for p in test_pots]
    cal_ms = 1000.0 * (time.perf_counter() - t0) / len(test_pots)
    hard_res = [hard_sat_team_allocation(p) for p in test_pots]
    hard_preds = [x[0] for x in hard_res]
    unsat_rate = float(np.mean([x[1] == "unsat" for x in hard_res]))
    tie_rate = float(np.mean([x[1] == "sat_tie" for x in hard_res]))

    preds_map = {
        "Direct": [base_cache[str(i)]["direct"]["pred"] for i in test_idx],
        "CoT": [base_cache[str(i)]["cot"]["pred"] for i in test_idx],
        "RAG_Top3": [base_cache[str(i)]["rag_top3"]["pred"] for i in test_idx],
        "Hard_SAT": hard_preds,
        "SoftBus_Def": soft_def,
        "SoftBus_Cal": soft_cal,
    }
    ms_map = {
        "Direct": float(np.mean([base_cache[str(i)]["direct"]["ms"] for i in test_idx])),
        "CoT": float(np.mean([base_cache[str(i)]["cot"]["ms"] for i in test_idx])),
        "RAG_Top3": float(np.mean([base_cache[str(i)]["rag_top3"]["ms"] for i in test_idx])),
        "Hard_SAT": def_ms,
        "SoftBus_Def": def_ms,
        "SoftBus_Cal": cal_ms,
    }
    c_cis, c_ps = cluster_bootstrap_acc_and_paired_p(preds_map, golds, list(range(len(golds))), "SoftBus_Cal")

    methods = []
    for name, pr in preds_map.items():
        corr = [int(a == b) for a, b in zip(pr, golds)]
        acc, lo, hi = bootstrap_ci(corr)
        row = {
            "name": name, "n": len(golds), "correct": int(sum(corr)),
            "accuracy": round(acc, 4), "item_ci95": [round(lo, 4), round(hi, 4)],
            "cluster_ci95": c_cis[name], "mean_ms": round(ms_map[name], 2),
        }
        if name != "SoftBus_Cal":
            row["mcnemar_vs_softbus_cal"] = exact_mcnemar_p(preds_map["SoftBus_Cal"], pr, golds)
            row["cluster_p_vs_softbus_cal"] = c_ps[name]
        if name == "Hard_SAT":
            row["unsat_rate"] = round(unsat_rate, 4)
            row["tie_rate"] = round(tie_rate, 4)
        if name == "CoT":
            row["fallback"] = sum(int(base_cache[str(i)]["cot"]["fallback"]) for i in test_idx)
            row["truncated"] = sum(int(base_cache[str(i)]["cot"]["truncated"]) for i in test_idx)
        methods.append(row)

    summary = {
        "null_ab_shifts": {k: round(v, 4) for k, v in shifts.items()} if ir_miss else None,
        "dev_cal": {"acc": f"{best_acc}/16", "cfg": best_cfg},
        "n_test": len(golds),
        "extract_offline_ms": round(float(np.mean([ir_cache[str(i)]["extract_ms"] for i in test_idx])), 1),
        "methods": methods,
    }
    out_p = RESULTS_DIR / "gate1_musr_team_summary.json"
    save_json(out_p, summary)
    print(f"\n=== GATE 1 TEAM ALLOCATION SUMMARY ({out_p}) ===")
    print(f"dev_cal={best_acc}/16 cfg={best_cfg} | offline={summary['extract_offline_ms']}ms")
    for m in methods:
        mc = m.get("mcnemar_vs_softbus_cal")
        ps = f"mc_p={mc['p_two_sided']:.4f} ({mc['b_a_win']}-{mc['c_b_win']})" if mc else "REF"
        print(f"  {m['name']:12s} | {m['correct']:3d}/{m['n']} ({m['accuracy']*100:5.1f}%) CI=[{m['item_ci95'][0]*100:4.1f},{m['item_ci95'][1]*100:4.1f}] | {m['mean_ms']:7.1f}ms | {ps}")


if __name__ == "__main__":
    main()
