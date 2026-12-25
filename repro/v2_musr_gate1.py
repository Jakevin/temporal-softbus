#!/usr/bin/env python3
"""Gate 1 Exp 1a: Full-scale TAUR-Lab/MuSR benchmark (OP n=256, MM n=250).

Zero-leakage story-aligned split:
  - OP: dev = 0..15 (n=16, 4 stories), test = 16..255 (n=240, 60 unique stories)
  - MM: dev = 0..15 (n=16, 8 pairs),   test = 16..249 (n=234, 117 paired cases)

Reuses Gate 0 caches cleanly, deduplicates OP physical probes across the 2 questions per
story sharing the same (narrative, obj), and computes BOTH item-level McNemar AND
story/pair-clustered bootstrap 95% CIs & paired two-sided p-values (R=10,000, seed=42).
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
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
    bootstrap_ci,
    calibrate_mm_on_dev,
    calibrate_op_on_dev,
    compute_null_ab_shifts,
    eval_mm_items,
    eval_op_items,
    exact_mcnemar_p,
    extract_mm_softir_item,
    format_chat_prompt,
    get_single_token_id,
    load_musr_rows,
    load_or_init_json,
    make_mc_prompt,
    next_token_probs,
    object_mentioned_in_scene,
    parse_mc_answer,
    parse_op_question,
    save_json,
    split_paragraphs,
    yes_no_prob,
)
from temporal_softbus import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    hard_sat_whodunit,
    hard_state_epistemic_belief,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)


def _nar_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def cluster_bootstrap_acc_and_paired_p(
    preds_map: Dict[str, Sequence[int]],
    golds: Sequence[int],
    cluster_ids: Sequence[int],
    ref_key: str,
    R: int = 10_000,
    seed: int = 42,
) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
    """Fast vectorized cluster bootstrap for accuracy 95% CIs & paired two-sided p."""
    g = np.asarray(golds, dtype=np.int32)
    uniq = sorted(set(cluster_ids))
    c2i = {c: i for i, c in enumerate(uniq)}
    K = len(uniq)
    N = len(g)
    A = np.zeros((K, N), dtype=np.float64)
    for idx, cid in enumerate(cluster_ids):
        A[c2i[cid], idx] = 1.0

    rng = np.random.default_rng(seed)
    M = rng.multinomial(K, np.full(K, 1.0 / K), size=R).astype(np.float64)  # (R, K)
    W = M @ A  # (R, N)
    w_sum = np.maximum(W.sum(axis=1), 1e-12)

    boot_acc: Dict[str, np.ndarray] = {}
    ci_out: Dict[str, List[float]] = {}
    for k, pr in preds_map.items():
        corr = (np.asarray(pr, dtype=np.int32) == g).astype(np.float64)
        ab = (W @ corr) / w_sum
        boot_acc[k] = ab
        lo, hi = np.quantile(ab, [0.025, 0.975])
        ci_out[k] = [round(float(lo), 4), round(float(hi), 4)]

    ref_b = boot_acc[ref_key]
    p_out: Dict[str, float] = {}
    for k, ab in boot_acc.items():
        if k == ref_key:
            continue
        delta = ref_b - ab
        p = min(1.0, 2.0 * min(float(np.mean(delta <= 0.0)), float(np.mean(delta >= 0.0))))
        p_out[k] = round(p, 5)
    return ci_out, p_out


def extract_op_item_dedup(
    model: Any,
    tok: Any,
    row: Dict[str, Any],
    cand_map: Dict[str, int],
    phys_cache: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Same exact Factorized Yes/No Soft-IR as Gate 0, reusing (story, obj) phys probes."""
    agent, obj = parse_op_question(row["question"])
    choices = row["choices"]
    n_c = len(choices)
    opt_letters = LETTERS[:n_c]
    loc_ids = [cand_map[l] for l in opt_letters]
    yn_ids = [cand_map["No"], cand_map["Yes"]]
    opt_block = "\n".join(f"{l}) {c}" for l, c in zip(opt_letters, choices))

    paras = split_paragraphs(row["narrative"])
    sys_yn = "You are a precise narrative state tracker. Answer with ONLY Yes or No."
    sys_loc = "You are a precise narrative state tracker. Output ONLY ONE single capital letter."

    pkey = (_nar_hash(row["narrative"]), obj.lower().strip())
    obj_phys_map = phys_cache.setdefault(pkey, {})

    scenes_out: List[Dict[str, Any]] = []
    n_active = 0
    t0 = time.perf_counter()
    for si, para in enumerate(paras):
        if not object_mentioned_in_scene(obj, para):
            u_fill = 0.02 / float(n_c)
            phys_probs = {c: u_fill for c in choices}
            phys_probs["NONE"] = 0.98
            obs_probs = {c: u_fill for c in choices}
            obs_probs["NONE"] = 0.98
            scenes_out.append(
                {"scene_idx": si, "active": False, "text": para[:280], "phys_probs": phys_probs, "obs_probs": obs_probs}
            )
            continue

        n_active += 1
        if si in obj_phys_map:
            cached = obj_phys_map[si]
            p_phys_yes = cached["p_phys_yes"]
            p_phys_loc_raw = cached["p_phys_loc_raw"]
            phys_probs = dict(cached["phys_probs"])
        else:
            u_phys_yn = (
                f"Scene:\n{para}\n\n"
                f"Question: In this scene, is the {obj} explicitly located at, kept at, placed onto, "
                f"or moved to a specific location?\nAnswer Yes or No:"
            )
            p_phys_yes = yes_no_prob(model, tok, format_chat_prompt(tok, u_phys_yn, sys_yn), yn_ids)
            u_phys_loc = (
                f"Scene:\n{para}\n\n"
                f"Question: In this scene, which location is the {obj} located at, kept at, placed onto, or moved to?\n"
                f"{opt_block}\nOutput ONLY the single capital letter:"
            )
            p_phys_loc_raw = next_token_probs(model, tok, format_chat_prompt(tok, u_phys_loc, sys_loc), opt_letters, loc_ids)
            phys_probs = {choices[i]: p_phys_yes * p_phys_loc_raw[opt_letters[i]] for i in range(n_c)}
            phys_probs["NONE"] = 1.0 - p_phys_yes
            obj_phys_map[si] = {
                "p_phys_yes": p_phys_yes,
                "p_phys_loc_raw": p_phys_loc_raw,
                "phys_probs": phys_probs,
            }

        u_obs_yn = (
            f"Scene:\n{para}\n\n"
            f"Question: In this scene, does {agent} directly place, touch, see, glimpse, watch, "
            f"or share awareness of the {obj}'s location? "
            f"Answer No if {agent} is absent, distracted, blocked from view, or unaware of what happened to the {obj}.\n"
            f"Answer Yes or No:"
        )
        p_obs_yes = yes_no_prob(model, tok, format_chat_prompt(tok, u_obs_yn, sys_yn), yn_ids)
        if p_obs_yes >= 0.05:
            u_obs_loc = (
                f"Scene:\n{para}\n\n"
                f"Question: In this scene, at which location does {agent} place, see, glimpse, or know the {obj} to be?\n"
                f"{opt_block}\nOutput ONLY the single capital letter:"
            )
            p_obs_loc_raw = next_token_probs(model, tok, format_chat_prompt(tok, u_obs_loc, sys_loc), opt_letters, loc_ids)
        else:
            p_obs_loc_raw = p_phys_loc_raw
        obs_probs = {choices[i]: p_obs_yes * p_obs_loc_raw[opt_letters[i]] for i in range(n_c)}
        obs_probs["NONE"] = 1.0 - p_obs_yes

        scenes_out.append(
            {
                "scene_idx": si,
                "active": True,
                "p_phys_yes": round(p_phys_yes, 4),
                "p_obs_yes": round(p_obs_yes, 4),
                "text": para[:280],
                "phys_probs": phys_probs,
                "obs_probs": obs_probs,
            }
        )
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    return {
        "agent": agent,
        "obj": obj,
        "choices": choices,
        "answer_index": row["answer_index"],
        "n_scenes": len(scenes_out),
        "n_active_scenes": n_active,
        "extract_ms": elapsed_ms,
        "scenes": scenes_out,
    }


def retrieve_missing_rag(
    op_rows: List[Dict[str, Any]],
    mm_rows: List[Dict[str, Any]],
    rag_cache: Dict[str, Dict[str, Any]],
    k: int = 3,
) -> Dict[str, Dict[str, Any]]:
    op_need = [i for i in range(16, len(op_rows)) if str(i) not in rag_cache.get("op", {})]
    mm_need = [i for i in range(16, len(mm_rows)) if str(i) not in rag_cache.get("mm", {})]
    if not op_need and not mm_need:
        return rag_cache

    from mlx_lm.models.qwen3 import Model as Qwen3Model, ModelArgs as Qwen3Args
    from transformers import AutoTokenizer

    print(f"=== Loading Qwen3-Embedding-0.6B for RAG (op={len(op_need)}, mm={len(mm_need)}) ===", flush=True)
    cfg = json.load((Path(EMB06B) / "config.json").open())
    wrapper = Qwen3Model(Qwen3Args.from_dict(cfg))
    emb_bb = wrapper.model
    emb_bb.load_weights(list(mx.load(str(Path(EMB06B) / "model.safetensors")).items()), strict=True)
    emb_tok = AutoTokenizer.from_pretrained(EMB06B)

    def encode_one(text: str) -> np.ndarray:
        ids = mx.array([emb_tok.encode(text)[:384]], dtype=mx.int32)
        h = emb_bb(ids)[:, -1, :].astype(mx.float32)
        h = h / (mx.sqrt(mx.sum(h * h, axis=-1, keepdims=True)) + 1e-8)
        mx.eval(h)
        return np.array(h[0], dtype=np.float32)

    for task, rows, need in (("op", op_rows, op_need), ("mm", mm_rows, mm_need)):
        rag_cache.setdefault(task, {})
        para_cache: Dict[str, Tuple[List[str], np.ndarray]] = {}
        for j, idx in enumerate(need):
            row = rows[idx]
            t0 = time.perf_counter()
            nar = row["narrative"]
            nh = _nar_hash(nar)
            if nh not in para_cache:
                paras = split_paragraphs(nar)
                vecs = np.stack([encode_one(p) for p in paras], axis=0)
                para_cache[nh] = (paras, vecs)
            paras, vecs = para_cache[nh]
            q_str = f"{row['question']} Options: {', '.join(row['choices'])}"
            qv = encode_one(q_str)
            sims = vecs @ qv
            top_ids = sorted(np.argsort(-sims)[:k].tolist())
            ctx = "\n\n".join(paras[p_i] for p_i in top_ids)
            rag_cache[task][str(idx)] = {
                "context": ctx,
                "top_para_idxs": top_ids,
                "retrieval_ms": 1000.0 * (time.perf_counter() - t0),
            }
            if (j + 1) % 40 == 0 or j + 1 == len(need):
                print(f"  [RAG {task.upper()}] +{j + 1}/{len(need)}", flush=True)

    del wrapper, emb_bb, emb_tok
    mx.clear_cache()
    gc.collect()
    return rag_cache


def main() -> None:
    op_rows = load_musr_rows("object_placements.csv")  # 256 rows (64 stories)
    mm_rows = load_musr_rows("murder_mystery.csv")     # 250 rows (125 pairs)
    n_op, n_mm = len(op_rows), len(mm_rows)
    print(f"[OK] Loaded OP={n_op} rows, MM={n_mm} rows", flush=True)

    # Verify OP question regex across all 256 rows
    for i, r in enumerate(op_rows):
        parse_op_question(r["question"])
    print(f"[OK] OP question regex matched {n_op}/{n_op}", flush=True)

    # Full cache paths (pre-seeded from Gate 0 caches)
    op_cache_p = CACHE_DIR / "musr_op_softir_256.json"
    mm_cache_p = CACHE_DIR / "musr_mm_softir_250.json"
    rag_cache_p = CACHE_DIR / "musr_rag_top3_full.json"
    base_cache_p = CACHE_DIR / "musr_baselines_full.json"

    op_cache = load_or_init_json(op_cache_p)
    if not op_cache and (CACHE_DIR / "musr_op_softir_76.json").exists():
        op_cache = load_or_init_json(CACHE_DIR / "musr_op_softir_76.json")
    mm_cache = load_or_init_json(mm_cache_p)
    if not mm_cache and (CACHE_DIR / "musr_mm_softir_76.json").exists():
        mm_cache = load_or_init_json(CACHE_DIR / "musr_mm_softir_76.json")
    rag_cache = load_or_init_json(rag_cache_p)
    if not rag_cache and (CACHE_DIR / "musr_rag_top3_60.json").exists():
        rag_cache = load_or_init_json(CACHE_DIR / "musr_rag_top3_60.json")
    base_cache = load_or_init_json(base_cache_p)
    if not base_cache and (CACHE_DIR / "musr_baselines_60.json").exists():
        base_cache = load_or_init_json(CACHE_DIR / "musr_baselines_60.json")

    # Step 1: Retrieve missing RAG paragraphs
    rag_cache = retrieve_missing_rag(op_rows, mm_rows, rag_cache, k=3)
    save_json(rag_cache_p, rag_cache)

    # Step 2: Check if Qwen3-1.7B is needed
    op_miss = [i for i in range(n_op) if str(i) not in op_cache]
    mm_miss = [i for i in range(n_mm) if str(i) not in mm_cache]
    base_op_miss = [
        i for i in range(16, n_op)
        if not all(m in base_cache.get("op", {}).get(str(i), {}) for m in ("direct", "rag_top3", "cot"))
    ]
    base_mm_miss = [
        i for i in range(16, n_mm)
        if not all(m in base_cache.get("mm", {}).get(str(i), {}) for m in ("direct", "rag_top3", "cot"))
    ]

    if op_miss or mm_miss or base_op_miss or base_mm_miss:
        print(
            f"=== Loading Qwen3-1.7B (OP_ir={len(op_miss)}, MM_ir={len(mm_miss)}, "
            f"OP_base={len(base_op_miss)}, MM_base={len(base_mm_miss)}) ===",
            flush=True,
        )
        model, tok = lm_load(QWEN17B)
        cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}
        greedy_sampler = make_sampler(temp=0.0)

        # OP Soft-IR with exact (story, obj) physical dedup
        phys_cache: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = {}
        t0 = time.perf_counter()
        for j, idx in enumerate(op_miss):
            op_cache[str(idx)] = extract_op_item_dedup(model, tok, op_rows[idx], cand_map, phys_cache)
            if (j + 1) % 20 == 0 or j + 1 == len(op_miss):
                save_json(op_cache_p, op_cache)
                print(f"  [OP Soft-IR] +{j + 1}/{len(op_miss)} ({len(op_cache)}/{n_op}, {time.perf_counter()-t0:.1f}s)", flush=True)

        # MM Soft-IR with exact same null-passage A/B shifts
        if mm_miss:
            ab_shifts = compute_null_ab_shifts(model, tok, cand_map)
            print("  Null A/B shifts:", {k: round(v, 4) for k, v in ab_shifts.items()}, flush=True)
            t0 = time.perf_counter()
            for j, idx in enumerate(mm_miss):
                mm_cache[str(idx)] = extract_mm_softir_item(model, tok, mm_rows[idx], cand_map, ab_shifts=ab_shifts)
                if (j + 1) % 20 == 0 or j + 1 == len(mm_miss):
                    save_json(mm_cache_p, mm_cache)
                    print(f"  [MM Soft-IR] +{j + 1}/{len(mm_miss)} ({len(mm_cache)}/{n_mm}, {time.perf_counter()-t0:.1f}s)", flush=True)

        # Direct, RAG, CoT baselines on remaining test rows
        for task, rows, miss in (("op", op_rows, base_op_miss), ("mm", mm_rows, base_mm_miss)):
            base_cache.setdefault(task, {})
            t0 = time.perf_counter()
            for j, idx in enumerate(miss):
                key = str(idx)
                entry = base_cache[task].get(key, {})
                row = rows[idx]
                opt_letters = LETTERS[: len(row["choices"])]
                cand_ids = [cand_map[l] for l in opt_letters]

                if "direct" not in entry:
                    prompt = format_chat_prompt(tok, make_mc_prompt(row["narrative"], row["question"], row["choices"], cot=False))
                    ts = time.perf_counter()
                    probs = next_token_probs(model, tok, prompt, opt_letters, cand_ids)
                    ms = 1000.0 * (time.perf_counter() - ts)
                    entry["direct"] = {"pred": max(range(len(opt_letters)), key=lambda i: probs[opt_letters[i]]), "ms": ms, "probs": probs}

                if "rag_top3" not in entry:
                    rinfo = rag_cache[task][key]
                    prompt = format_chat_prompt(tok, make_mc_prompt(rinfo["context"], row["question"], row["choices"], cot=False))
                    ts = time.perf_counter()
                    probs = next_token_probs(model, tok, prompt, opt_letters, cand_ids)
                    ms = rinfo["retrieval_ms"] + 1000.0 * (time.perf_counter() - ts)
                    entry["rag_top3"] = {"pred": max(range(len(opt_letters)), key=lambda i: probs[opt_letters[i]]), "ms": ms, "probs": probs}

                if "cot" not in entry:
                    prompt = format_chat_prompt(tok, make_mc_prompt(row["narrative"], row["question"], row["choices"], cot=True))
                    ts = time.perf_counter()
                    gen_text = generate(model, tok, prompt=prompt, max_tokens=320, sampler=greedy_sampler, verbose=False)
                    ms = 1000.0 * (time.perf_counter() - ts)
                    parsed = parse_mc_answer(gen_text, len(row["choices"]))
                    fb = parsed is None
                    if parsed is None:
                        parsed = entry["direct"]["pred"]
                    trunc = len(tok.encode(gen_text, add_special_tokens=False)) >= 316
                    entry["cot"] = {"pred": int(parsed), "ms": ms, "fallback": bool(fb), "truncated": bool(trunc), "tail": gen_text[-120:]}

                base_cache[task][key] = entry
                if (j + 1) % 20 == 0 or j + 1 == len(miss):
                    save_json(base_cache_p, base_cache)
                    print(f"  [{task.upper()} Baselines] +{j + 1}/{len(miss)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        del model, tok
        mx.clear_cache()
        gc.collect()

    # Step 3: Evaluate with dev=0..15 ONLY -> full held-out test
    op_dev = [op_cache[str(i)] for i in range(16)]
    op_test_idx = list(range(16, n_op))
    op_test = [op_cache[str(i)] for i in op_test_idx]
    mm_dev = [mm_cache[str(i)] for i in range(16)]
    mm_test_idx = list(range(16, n_mm))
    mm_test = [mm_cache[str(i)] for i in mm_test_idx]

    # Story clusters: OP shares exact narrative (4 qs/story -> 60 clusters); MM shares sorted suspect pair (2 rows/pair -> 117 clusters)
    op_nar_map: Dict[str, int] = {}
    op_clusters = []
    for i in op_test_idx:
        nh = _nar_hash(op_rows[i]["narrative"])
        op_clusters.append(op_nar_map.setdefault(nh, len(op_nar_map)))

    mm_pair_map: Dict[Tuple[str, ...], int] = {}
    mm_clusters = []
    for i in mm_test_idx:
        pk = tuple(sorted(mm_rows[i]["choices"]))
        mm_clusters.append(mm_pair_map.setdefault(pk, len(mm_pair_map)))

    op_cfg, op_dev_acc = calibrate_op_on_dev(op_dev)
    mm_cfg, mm_dev_acc = calibrate_mm_on_dev(mm_dev)

    # OP preds
    op_golds = [it["answer_index"] for it in op_test]
    op_soft_def, _, op_def_ms = eval_op_items(op_test)
    op_soft_cal, _, op_cal_ms = eval_op_items(op_test, **op_cfg)
    op_hard, op_confs = [], []
    for it in op_test:
        hp, hc = hard_state_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in it["scenes"]], it["choices"])
        op_hard.append(hp); op_confs.append(int(hc))
    op_preds_map = {
        "Direct": [base_cache["op"][str(i)]["direct"]["pred"] for i in op_test_idx],
        "CoT": [base_cache["op"][str(i)]["cot"]["pred"] for i in op_test_idx],
        "RAG_Top3": [base_cache["op"][str(i)]["rag_top3"]["pred"] for i in op_test_idx],
        "Hard_State": op_hard,
        "SoftBus_Def": op_soft_def,
        "SoftBus_Cal": op_soft_cal,
    }
    op_ms_map = {
        "Direct": float(np.mean([base_cache["op"][str(i)]["direct"]["ms"] for i in op_test_idx])),
        "CoT": float(np.mean([base_cache["op"][str(i)]["cot"]["ms"] for i in op_test_idx])),
        "RAG_Top3": float(np.mean([base_cache["op"][str(i)]["rag_top3"]["ms"] for i in op_test_idx])),
        "Hard_State": op_def_ms,
        "SoftBus_Def": op_def_ms,
        "SoftBus_Cal": op_cal_ms,
    }

    # MM preds
    mm_golds = [it["answer_index"] for it in mm_test]
    mm_soft_def, _, mm_def_ms = eval_mm_items(mm_test)
    mm_soft_cal, _, mm_cal_ms = eval_mm_items(mm_test, **mm_cfg)
    mm_hard, mm_stats = [], []
    for it in mm_test:
        hp, st = hard_sat_whodunit(it["suspects"], [SuspectSceneClaim.from_dict(c) for c in it["claims"]])
        mm_hard.append(hp); mm_stats.append(st)
    mm_preds_map = {
        "Direct": [base_cache["mm"][str(i)]["direct"]["pred"] for i in mm_test_idx],
        "CoT": [base_cache["mm"][str(i)]["cot"]["pred"] for i in mm_test_idx],
        "RAG_Top3": [base_cache["mm"][str(i)]["rag_top3"]["pred"] for i in mm_test_idx],
        "Hard_SAT": mm_hard,
        "SoftBus_Def": mm_soft_def,
        "SoftBus_Cal": mm_soft_cal,
    }
    mm_ms_map = {
        "Direct": float(np.mean([base_cache["mm"][str(i)]["direct"]["ms"] for i in mm_test_idx])),
        "CoT": float(np.mean([base_cache["mm"][str(i)]["cot"]["ms"] for i in mm_test_idx])),
        "RAG_Top3": float(np.mean([base_cache["mm"][str(i)]["rag_top3"]["ms"] for i in mm_test_idx])),
        "Hard_SAT": mm_def_ms,
        "SoftBus_Def": mm_def_ms,
        "SoftBus_Cal": mm_cal_ms,
    }

    def build_task_summary(preds_map, ms_map, golds, clusters, n_clusters, ext_ms, extras=None):
        c_cis, c_ps = cluster_bootstrap_acc_and_paired_p(preds_map, golds, clusters, "SoftBus_Cal")
        methods = []
        for name, pr in preds_map.items():
            corr = [int(a == b) for a, b in zip(pr, golds)]
            acc, lo, hi = bootstrap_ci(corr)
            row = {
                "name": name,
                "n": len(golds),
                "correct": int(sum(corr)),
                "accuracy": round(acc, 4),
                "item_ci95": [round(lo, 4), round(hi, 4)],
                "cluster_ci95": c_cis[name],
                "mean_ms": round(ms_map[name], 2),
            }
            if name != "SoftBus_Cal":
                row["mcnemar_vs_softbus_cal"] = exact_mcnemar_p(preds_map["SoftBus_Cal"], pr, golds)
                row["cluster_p_vs_softbus_cal"] = c_ps[name]
            if extras and name in extras:
                row.update(extras[name])
            methods.append(row)
        return {"n_test": len(golds), "n_clusters": n_clusters, "extract_offline_ms": round(ext_ms, 1), "methods": methods}

    summary = {
        "op_dev_cal": {"acc": f"{op_dev_acc}/16", "cfg": op_cfg},
        "mm_dev_cal": {"acc": f"{mm_dev_acc}/16", "cfg": mm_cfg},
        "tasks": {
            "object_placements": build_task_summary(
                op_preds_map,
                op_ms_map,
                op_golds,
                op_clusters,
                len(set(op_clusters)),
                float(np.mean([it["extract_ms"] for it in op_test])),
                extras={
                    "Hard_State": {"conflict_rate": round(float(np.mean(op_confs)), 4)},
                    "CoT": {
                        "fallback": sum(int(base_cache["op"][str(i)]["cot"]["fallback"]) for i in op_test_idx),
                        "truncated": sum(int(base_cache["op"][str(i)]["cot"]["truncated"]) for i in op_test_idx),
                    },
                },
            ),
            "murder_mysteries": build_task_summary(
                mm_preds_map,
                mm_ms_map,
                mm_golds,
                mm_clusters,
                len(set(mm_clusters)),
                float(np.mean([it["extract_ms"] for it in mm_test])),
                extras={
                    "Hard_SAT": {
                        "unsat_rate": round(float(np.mean([s == "unsat" for s in mm_stats])), 4),
                        "tie_rate": round(float(np.mean([s == "sat_tie" for s in mm_stats])), 4),
                    },
                    "CoT": {
                        "fallback": sum(int(base_cache["mm"][str(i)]["cot"]["fallback"]) for i in mm_test_idx),
                        "truncated": sum(int(base_cache["mm"][str(i)]["cot"]["truncated"]) for i in mm_test_idx),
                    },
                },
            ),
        },
    }
    out_p = RESULTS_DIR / "gate1_musr_full_summary.json"
    save_json(out_p, summary)
    print(f"\n=== GATE 1 FULL MuSR SUMMARY ({out_p}) ===")
    for tname, tdata in summary["tasks"].items():
        print(f"\nTask: {tname} (n={tdata['n_test']}, clusters={tdata['n_clusters']}, offline={tdata['extract_offline_ms']}ms)")
        for m in tdata["methods"]:
            if "mcnemar_vs_softbus_cal" in m:
                mc = m["mcnemar_vs_softbus_cal"]
                p_str = f"mc_p={mc['p_two_sided']:.4f} ({mc['b_a_win']}-{mc['c_b_win']}) | cl_p={m['cluster_p_vs_softbus_cal']:.4f}"
            else:
                p_str = "REF"
            print(
                f"  {m['name']:12s} | {m['correct']:3d}/{m['n']} ({m['accuracy']*100:5.1f}%) "
                f"clCI=[{m['cluster_ci95'][0]*100:4.1f},{m['cluster_ci95'][1]*100:4.1f}] | "
                f"{m['mean_ms']:7.1f}ms | {p_str}"
            )


if __name__ == "__main__":
    main()
