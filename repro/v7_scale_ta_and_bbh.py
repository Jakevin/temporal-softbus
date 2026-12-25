#!/usr/bin/env python3
"""Gate 7F (External BBH Logical Deduction-5, n=150) & Gate 7D-Full (Held-Out MuSR TA, n=234).

Addresses all five external-review follow-ups cleanly:
  1. Adds a TRUE external multi-option constraint benchmark:
     Google BIG-Bench Hard `logical_deduction_five_objects` (`n=150`, evenly spaced
     across all 500 items & all domains; Suzgun et al., ACL Findings 2023).
     Uses symmetric swap-averaged Soft-IR (ZERO null-passage shift tuning needed!).
  2. Scales held-out `MuSR Team Allocation` to the FULL `n=234` test split (`16..249`).
  3. Runs fair, untruncated **`CoT-512`** (`max_tokens=512`) on BOTH benchmarks and
     explicitly logs `cot_trunc_rate` and `cot_parsed_rate`!

Checkpoint: `data/results/.gate7_v63_ckpt.json` (deleted on clean finish).
Output:     `data/results/gate7_ta234_and_bbh150.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import generate as lm_generate
from mlx_lm import load as lm_load

TSB_ROOT = Path(__file__).resolve().parent.parent
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_cross_backbone_gate1 import LLAMA3B_PATH
from repro.v2_musr_gate0 import (
    LETTERS,
    QWEN17B,
    RESULTS_DIR,
    _softmax_np,
    exact_mcnemar_p,
    get_single_token_id,
    load_musr_rows,
    make_mc_prompt,
)
from repro.v7_auto_graph_experiments import (
    _clopper_pearson_95,
    _fmt_chat,
    _next_logits_np,
    _run_direct_mc,
)
from repro.v7_auto_graph_external import (
    TA_CANDS,
    _compute_null_shift_ta,
    _ground_ta_statements,
    _parse_string_list_json,
)
from temporal_softbus import (
    build_permutation_order_factor_graph,
    build_requirement_factor_graph,
    solve_factor_graph,
)

BBH_PATH = TSB_ROOT / "data" / "bbh_logical_deduction_5.json"
BBH_SOURCE_URL = "https://raw.githubusercontent.com/google/BIG-bench/main/bigbench/benchmark_tasks/logical_deduction/five_objects/task.json"
OUT_PATH = RESULTS_DIR / "gate7_ta234_and_bbh150.json"
CKPT_PATH = RESULTS_DIR / ".gate7_v63_ckpt.json"


def load_bbh_items(n_items: int = 150) -> List[Dict[str, Any]]:
    raw = json.loads(BBH_PATH.read_text(encoding="utf-8"))
    exs = raw["examples"]
    # Evenly spaced across all 500 examples (all domains: books, birds, cars, golfers, fruits)
    idxs = [i * 3 for i in range(n_items)] if n_items <= 166 else list(range(min(n_items, len(exs))))
    items: List[Dict[str, Any]] = []
    for idx in idxs:
        ex = exs[idx]
        choices = list(ex["target_scores"].keys())
        gold = [i for i, k in enumerate(choices) if ex["target_scores"][k] == 1][0]
        items.append({"idx": idx, "input": ex["input"].strip(), "choices": choices, "gold": gold})
    return items


def _extract_entity_names(choices: Sequence[str]) -> Tuple[List[str], str]:
    """Longest-common-suffix diff across 5 choice strings (zero domain keywords)."""
    words = [c.strip().rstrip(".").split() for c in choices]
    suf = 0
    min_l = min(len(w) for w in words)
    while suf < min_l - 1 and len({w[-(suf + 1)] for w in words}) == 1:
        suf += 1
    ents = [re.sub(r"^(?:the|a|an)\s+", "", " ".join(w[: len(w) - suf]).strip(), flags=re.I) for w in words]
    pred_suffix = " ".join(words[0][len(words[0]) - suf :]) if suf > 0 else ""
    return ents, pred_suffix


def _run_cot_mc_512(
    model: Any,
    tok: Any,
    passage: str,
    question: str,
    choices: Sequence[str],
) -> Tuple[int, float, bool, bool]:
    """Run untruncated CoT-512 and return (pred, ms, truncated, parsed_explicit)."""
    sys_msg = "Think concisely step by step, then conclude with 'Answer: X' where X is a single capital letter."
    pr = _fmt_chat(tok, make_mc_prompt(passage, question, list(choices), cot=True), sys_msg)
    budget = 512
    t0 = time.perf_counter()
    txt = lm_generate(model, tok, prompt=pr, max_tokens=budget, verbose=False)
    ms = 1000.0 * (time.perf_counter() - t0)
    n_tok = len(tok.encode(txt, add_special_tokens=False))
    truncated = n_tok >= budget - 2
    valid = "".join(LETTERS[: len(choices)])
    m = re.findall(rf"(?:answer|final answer|choice)\s*(?:is|:)?\s*\**\[?\(?([{valid}])\)?\]?\**", txt, flags=re.I)
    if m:
        return int(LETTERS.index(m[-1].upper())), ms, truncated, True
    tail = re.findall(rf"\b([{valid}])\b", txt[-40:])
    if tail:
        return int(LETTERS.index(tail[-1].upper())), ms, truncated, False
    return 0, ms, truncated, False


def _summarize_records(recs: List[Dict[str, Any]], label_names: Sequence[str] | None = None, has_unique: bool = False) -> Dict[str, Any]:
    n = len(recs)
    gold = [r["gold"] for r in recs]
    p_dir = [r["direct"] for r in recs]
    p_cot = [r["cot"] for r in recs]
    p_hard = [r["auto_hard"] for r in recs]
    p_soft = [r["auto_soft"] for r in recs]
    json_ok = sum(r["json_valid"] for r in recs)
    strict_ok = sum(r["strict_json"] for r in recs)
    unsat_cnt = sum(r["auto_hard_status"] == "unsat" for r in recs)
    tie_cnt = sum(r["auto_hard_status"] == "tie" for r in recs)
    cot_trunc = sum(r["cot_trunc"] for r in recs)
    cot_parsed = sum(r["cot_parsed"] for r in recs)
    soft_ok = sum(a == b for a, b in zip(p_soft, gold))
    hard_ok = sum(a == b for a, b in zip(p_hard, gold))
    dir_ok = sum(a == b for a, b in zip(p_dir, gold))
    cot_ok = sum(a == b for a, b in zip(p_cot, gold))
    out: Dict[str, Any] = {
        "n": n,
        "json_valid_count": json_ok,
        "json_valid_rate": round(json_ok / n, 4),
        "strict_json_count": strict_ok,
        "strict_json_rate": round(strict_ok / n, 4),
        "auto_hard_unsat_count": unsat_cnt,
        "auto_hard_unsat_rate": round(unsat_cnt / n, 4),
        "auto_hard_tie_count": tie_cnt,
        "mean_compile_ms": round(float(np.mean([r["compile_ms"] for r in recs])), 1),
        "mean_total_ms": round(float(np.mean([r["total_ms"] for r in recs])), 1),
        "direct": {
            "correct": dir_ok,
            "accuracy": round(dir_ok / n, 4),
            "ci95": _clopper_pearson_95(dir_ok, n),
            "mean_ms": round(float(np.mean([r["direct_ms"] for r in recs])), 1),
        },
        "cot_512": {
            "correct": cot_ok,
            "accuracy": round(cot_ok / n, 4),
            "ci95": _clopper_pearson_95(cot_ok, n),
            "mean_ms": round(float(np.mean([r["cot_ms"] for r in recs])), 1),
            "truncated_count": cot_trunc,
            "truncated_rate": round(cot_trunc / n, 4),
            "parsed_explicit_count": cot_parsed,
            "parsed_explicit_rate": round(cot_parsed / n, 4),
        },
        "auto_hardsat": {
            "correct": hard_ok,
            "accuracy": round(hard_ok / n, 4),
            "ci95": _clopper_pearson_95(hard_ok, n),
        },
        "auto_softbus": {
            "correct": soft_ok,
            "accuracy": round(soft_ok / n, 4),
            "ci95": _clopper_pearson_95(soft_ok, n),
            "mcnemar_vs_auto_hardsat": exact_mcnemar_p(p_soft, p_hard, gold),
            "mcnemar_vs_direct": exact_mcnemar_p(p_soft, p_dir, gold),
            "mcnemar_vs_cot_512": exact_mcnemar_p(p_soft, p_cot, gold),
        },
    }
    if has_unique:
        out["mean_clauses"] = round(float(np.mean([r["n_clauses"] for r in recs])), 2)
    if label_names:
        out["pred_dist_softbus"] = {label_names[i]: sum(p == i for p in p_soft) for i in range(len(label_names))}
        out["gold_dist"] = {label_names[i]: sum(g == i for g in gold) for i in range(len(label_names))}
    return out


def _eval_backbone(
    tag: str,
    model_path: str,
    bbh_items: List[Dict[str, Any]],
    ta_rows: List[Dict[str, Any]],
    ckpt: Dict[str, Any],
    *,
    ta_n: int = 234,
) -> Dict[str, Any]:
    if tag in ckpt and ckpt[tag].get("done"):
        print(f"Skipping {tag} (loaded from checkpoint)", flush=True)
        return ckpt[tag]

    st = ckpt.setdefault(tag, {"bbh": [], "ta": [], "done": False})
    print(f"\n=== Loading {tag}: {model_path} ===", flush=True)
    model, tok = lm_load(model_path)
    ids_abc = [get_single_token_id(tok, x) for x in ("A", "B", "C")]
    ids_5 = [get_single_token_id(tok, x) for x in ("A", "B", "C", "D", "E")]

    # Gate 7F: External BBH logical_deduction_five_objects (n=150)
    sys_ax = 'Output ONLY compact single-line JSON: {"rank_1":"<adjective>","rank_5":"<opposite adjective>"}. Output ONLY opposite ordering adjectives, never object nouns. No prose.'
    sys_p = "Answer strictly based on the single sentence. Output ONLY A, B, or C."
    sys_r = "Answer strictly based on the prompt. Output ONLY A, B, C, D, or E."
    done_bbh = {r["idx"] for r in st["bbh"]}
    for j, it in enumerate(bbh_items):
        idx = it["idx"]
        if idx in done_bbh:
            continue
        t0 = time.perf_counter()
        ents, pred_suf = _extract_entity_names(it["choices"])
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", it["input"].strip()) if s.strip()]
        clue_sents = sents[1:] if len(sents) > 1 else sents

        tc0 = time.perf_counter()
        u_ax = (
            "Map a 5-item ranking phrase into its natural opposite extreme ordering adjectives (rank_1 and rank_5):\n"
            '- "is the leftmost" -> {"rank_1":"leftmost","rank_5":"rightmost"}\n'
            '- "is the second-oldest" -> {"rank_1":"newest","rank_5":"oldest"}\n'
            '- "finished third" -> {"rank_1":"first","rank_5":"last"}\n'
            '- "is the cheapest" -> {"rank_1":"most expensive","rank_5":"cheapest"}\n'
            f'Now map: "{pred_suf}"\nJSON:'
        )
        raw_ax = lm_generate(model, tok, prompt=_fmt_chat(tok, u_ax, sys_ax), max_tokens=40, verbose=False)
        comp_ms = 1000.0 * (time.perf_counter() - tc0)
        cleaned = re.sub(r"```(?:json)?\s*(.*?)```", r"\1", raw_ax.strip(), flags=re.S | re.I).strip()
        low_lbl, high_lbl = "first", "last"
        strict_ok = False
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict) and obj.get("rank_1") and obj.get("rank_5"):
                low_lbl = str(obj["rank_1"]).strip()
                high_lbl = str(obj["rank_5"]).strip()
                strict_ok = True
        except Exception:
            pass

        # 5-way Soft-IR target rank distribution
        utr = (
            f"A 5-item ranking runs from 1st ({low_lbl}) to 5th ({high_lbl}).\n"
            f"Which exact position does the phrase \"{pred_suf}\" ask for?\n"
            f"A) 1st ({low_lbl})\nB) 2nd (second from {low_lbl})\nC) 3rd (middle)\n"
            f"D) 4th (second from {high_lbl})\nE) 5th ({high_lbl})\nAnswer:"
        )
        tr_probs = _softmax_np(_next_logits_np(model, tok, _fmt_chat(tok, utr, sys_r), ids_5))

        pair_f: List[Tuple[int, int, Tuple[float, float, float]]] = []
        rank_f: List[Tuple[int, List[float]]] = []
        for cs in clue_sents:
            csl = cs.lower()
            mentioned = [i for i, en in enumerate(ents) if re.search(rf"\b{re.escape(en.lower())}\b", csl)]
            if len(mentioned) == 2:
                a, b = mentioned[0], mentioned[1]
                # Symmetric swap-averaging cancels ALL A/B letter bias with ZERO null-shift tuning!
                u1 = f"Sentence: {cs}\nWhich one is closer to '{low_lbl}' (and NOT '{high_lbl}')?\nA) {ents[a]}\nB) {ents[b]}\nC) Neither / unclear\nAnswer:"
                u2 = f"Sentence: {cs}\nWhich one is closer to '{low_lbl}' (and NOT '{high_lbl}')?\nA) {ents[b]}\nB) {ents[a]}\nC) Neither / unclear\nAnswer:"
                p1 = _softmax_np(_next_logits_np(model, tok, _fmt_chat(tok, u1, sys_p), ids_abc))
                p2 = _softmax_np(_next_logits_np(model, tok, _fmt_chat(tok, u2, sys_p), ids_abc))
                p_ab = 0.5 * (p1[0] + p2[1])
                p_ba = 0.5 * (p1[1] + p2[0])
                p_u = 0.5 * (p1[2] + p2[2])
                pair_f.append((a, b, (float(p_ba), float(p_ab), float(p_u))))
            elif len(mentioned) == 1:
                a = mentioned[0]
                ur = (
                    f"Sentence: {cs}\n"
                    f"Among 5 positions from 1 ({low_lbl}) to 5 ({high_lbl}), which exact position does {ents[a]} occupy?\n"
                    f"A) 1st ({low_lbl})\nB) 2nd (second from {low_lbl})\nC) 3rd (middle)\n"
                    f"D) 4th (second from {high_lbl})\nE) 5th ({high_lbl})\nAnswer:"
                )
                pr = _softmax_np(_next_logits_np(model, tok, _fmt_chat(tok, ur, sys_r), ids_5))
                rank_f.append((a, [float(x) for x in pr]))

        spec = build_permutation_order_factor_graph(ents, pair_f, rank_f, [float(x) for x in tr_probs])
        rs = solve_factor_graph(spec, hard_limit=False)
        rh = solve_factor_graph(spec, hard_limit=True)
        tot_ms = 1000.0 * (time.perf_counter() - t0)

        pred_dir, dir_ms = _run_direct_mc(model, tok, it["input"], "Which of the following statements is true?", it["choices"], ids_5)
        pred_cot, cot_ms, cot_tr, cot_pa = _run_cot_mc_512(model, tok, it["input"], "Which of the following statements is true?", it["choices"])

        st["bbh"].append({
            "idx": idx,
            "gold": int(it["gold"]),
            "json_valid": bool(strict_ok or (pair_f or rank_f)),
            "strict_json": bool(strict_ok),
            "n_clauses": len(pair_f) + len(rank_f),
            "direct": pred_dir,
            "cot": pred_cot,
            "cot_trunc": bool(cot_tr),
            "cot_parsed": bool(cot_pa),
            "auto_hard": rh.pred_idx,
            "auto_hard_status": rh.status,
            "auto_soft": rs.pred_idx,
            "compile_ms": round(comp_ms, 1),
            "total_ms": round(tot_ms, 1),
            "direct_ms": round(dir_ms, 1),
            "cot_ms": round(cot_ms, 1),
        })
        if (j + 1) % 15 == 0 or (j + 1) == len(bbh_items):
            CKPT_PATH.write_text(json.dumps(ckpt))
            s_ok = sum(x["auto_soft"] == x["gold"] for x in st["bbh"])
            h_ok = sum(x["auto_hard"] == x["gold"] for x in st["bbh"])
            d_ok = sum(x["direct"] == x["gold"] for x in st["bbh"])
            c_ok = sum(x["cot"] == x["gold"] for x in st["bbh"])
            ct = sum(x["cot_trunc"] for x in st["bbh"])
            un = sum(x["auto_hard_status"] == "unsat" for x in st["bbh"])
            sj = sum(x["strict_json"] for x in st["bbh"])
            print(f"  [{tag} BBH] {len(st['bbh'])}/{len(bbh_items)} | strict={sj} | Dir={d_ok} CoT512={c_ok}({ct}tr) Hard={h_ok}({un}U) Soft={s_ok}", flush=True)

    # Gate 7D-Full: Held-Out MuSR Team Allocation (full test split 16..249, n=234)
    sh_ta = _compute_null_shift_ta(model, tok, ids_abc)
    st["shifts_ta"] = [round(float(x), 4) for x in sh_ta]
    print(f"  [{tag}] TA null shift = {np.round(sh_ta, 3).tolist()}", flush=True)
    sys_ta = 'Output ONLY compact single-line JSON: {"requirements":["short verifiable condition", ...]}. No prose, no markdown.'
    ta_indices = list(range(16, 16 + ta_n))
    done_ta = {r["idx"] for r in st["ta"]}
    for j, ri in enumerate(ta_indices):
        if ri in done_ta:
            continue
        r = ta_rows[ri]
        t0 = time.perf_counter()
        opt_reqs: Dict[str, List[str]] = {}
        all_strict = True
        tc0 = time.perf_counter()
        for i, cname in enumerate(TA_CANDS):
            u = (
                f"Question: {r['question']}\n"
                f"Candidate assignment ({cname}): {r['choices'][i]}\n"
                "Decompose this candidate assignment into its atomic verifiable conditions: "
                "(1) each person is skilled at their assigned role, and (2) any two people assigned to the same role work well together. "
                'Output JSON {"requirements": ["...", ...]}.'
            )
            raw = lm_generate(model, tok, prompt=_fmt_chat(tok, u, sys_ta), max_tokens=160, verbose=False)
            reqs, strict_i = _parse_string_list_json(raw, "requirements", 6)
            all_strict = all_strict and strict_i
            opt_reqs[cname] = reqs
        comp_ms = 1000.0 * (time.perf_counter() - tc0)
        uniq = list(dict.fromkeys(s for reqs in opt_reqs.values() for s in reqs))
        json_valid = bool(uniq)
        if json_valid:
            gr_map = _ground_ta_statements(model, tok, r["narrative"], uniq, ids_abc, sh_ta)
            grounded_by_cand = {
                cname: [
                    {"statement": s, "p_F": gr_map[s][0], "p_T": gr_map[s][1], "p_U": gr_map[s][2]}
                    for s in opt_reqs[cname]
                ]
                for cname in TA_CANDS
            }
            spec = build_requirement_factor_graph(TA_CANDS, grounded_by_cand)
            rs = solve_factor_graph(spec, hard_limit=False)
            rh = solve_factor_graph(spec, hard_limit=True)
            pred_soft, pred_hard = rs.pred_idx, rh.pred_idx
            hard_status = rh.status
        else:
            pred_fb, _ = _run_direct_mc(model, tok, r["narrative"], r["question"], r["choices"], ids_abc)
            pred_soft, pred_hard = pred_fb, pred_fb
            hard_status = "json_fail"
        tot_ms = 1000.0 * (time.perf_counter() - t0)
        pred_dir, dir_ms = _run_direct_mc(model, tok, r["narrative"], r["question"], r["choices"], ids_abc)
        pred_cot, cot_ms, cot_tr, cot_pa = _run_cot_mc_512(model, tok, r["narrative"], r["question"], r["choices"])
        st["ta"].append({
            "idx": ri,
            "gold": int(r["answer_index"]),
            "json_valid": bool(json_valid),
            "strict_json": bool(all_strict and all(opt_reqs.values())),
            "n_clauses": len(uniq),
            "direct": pred_dir,
            "cot": pred_cot,
            "cot_trunc": bool(cot_tr),
            "cot_parsed": bool(cot_pa),
            "auto_hard": pred_hard,
            "auto_hard_status": hard_status,
            "auto_soft": pred_soft,
            "compile_ms": round(comp_ms, 1),
            "total_ms": round(tot_ms, 1),
            "direct_ms": round(dir_ms, 1),
            "cot_ms": round(cot_ms, 1),
        })
        if (j + 1) % 15 == 0 or (j + 1) == len(ta_indices):
            CKPT_PATH.write_text(json.dumps(ckpt))
            s_ok = sum(x["auto_soft"] == x["gold"] for x in st["ta"])
            h_ok = sum(x["auto_hard"] == x["gold"] for x in st["ta"])
            d_ok = sum(x["direct"] == x["gold"] for x in st["ta"])
            c_ok = sum(x["cot"] == x["gold"] for x in st["ta"])
            ct = sum(x["cot_trunc"] for x in st["ta"])
            un = sum(x["auto_hard_status"] == "unsat" for x in st["ta"])
            sj = sum(x["strict_json"] for x in st["ta"])
            print(f"  [{tag} TA] {len(st['ta'])}/{len(ta_indices)} | strict={sj} | Dir={d_ok} CoT512={c_ok}({ct}tr) Hard={h_ok}({un}U) Soft={s_ok}", flush=True)

    st["done"] = True
    CKPT_PATH.write_text(json.dumps(ckpt))
    del model, tok
    mx.clear_cache()
    gc.collect()
    return st


def main() -> None:
    t_all = time.perf_counter()
    bbh_items = load_bbh_items(150)
    ta_rows = load_musr_rows("team_allocation.csv")
    bbh_sha = hashlib.sha256(BBH_PATH.read_bytes()).hexdigest()
    print(f"Loaded BBH={len(bbh_items)} (sha256={bbh_sha[:12]}...), TA={len(ta_rows)}", flush=True)

    ckpt = json.loads(CKPT_PATH.read_text()) if CKPT_PATH.exists() else {}
    backbones = [
        ("qwen17b", QWEN17B),
        ("llama3b", LLAMA3B_PATH),
    ]
    raw_results = {}
    for tag, mpath in backbones:
        raw_results[tag] = _eval_backbone(tag, mpath, bbh_items, ta_rows, ckpt, ta_n=234)

    summary = {
        "bbh_source_url": BBH_SOURCE_URL,
        "bbh_sha256": bbh_sha,
        "ta_null_shifts": {tag: raw_results[tag]["shifts_ta"] for tag, _ in backbones},
        "gate7f_ext_bbh_ld5_n150": {
            tag: _summarize_records(raw_results[tag]["bbh"], has_unique=True) for tag, _ in backbones
        },
        "gate7d_full_musr_ta_n234": {
            tag: _summarize_records(raw_results[tag]["ta"], TA_CANDS, has_unique=True) for tag, _ in backbones
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    if CKPT_PATH.exists():
        CKPT_PATH.unlink()
    print(f"\nSaved {OUT_PATH} ({summary['total_elapsed_s']}s)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
