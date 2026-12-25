#!/usr/bin/env python3
"""Temporal SoftBus v4 Step 2:
  (A) External Zero-Shot Out-of-Benchmark ToMi Transfer (n=200: 100 FB + 100 TB, unique stories)
      - ZERO modification to MuSR's extract_op_softir_item & solve_temporal_epistemic_belief!
      - Baselines: Direct, Zero-Shot CoT (320 tok), SymbCoT (512 tok), Hard-State Argmax
  (B) Exact per-item MM CoT-1024 predictions (all 234 test items) -> 107-pair cluster CI & p_cl
  (C) Expanded OP Cross-Backbone & 27B-8bit Direct slice n=60 -> n=120 (16..135, 30 story clusters)

Checkpoints after each sub-experiment and strictly loads/unloads ONE LLM at a time.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load as lm_load
from mlx_lm.sample_utils import make_sampler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_learned_cartridge_gate1 import _nar_hash
from repro.v2_musr_gate0 import (
    CACHE_DIR,
    LETTERS,
    QWEN17B,
    RESULTS_DIR,
    bootstrap_ci,
    exact_mcnemar_p,
    extract_op_softir_item,
    format_chat_prompt,
    get_single_token_id,
    load_musr_rows,
    make_mc_prompt,
    next_token_probs,
    parse_mc_answer,
    save_json,
)
from repro.v2_musr_gate1 import cluster_bootstrap_acc_and_paired_p
from temporal_softbus import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    hard_state_epistemic_belief,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)

TOMI_PATH = REPO_ROOT / "data" / "v2" / "tomi_test_200.json"
TOMI_CACHE = CACHE_DIR / "tomi_200_results.json"
MM_COT1024_CACHE = CACHE_DIR / "musr_mm_cot1024_preds.json"
OP120_CACHE = CACHE_DIR / "op_120_cross_backbone.json"

import os
_MDL_DIR = os.environ.get("TEMPORAL_SOFTBUS_MODEL_DIR", "")
LLAMA3B = os.environ.get("LLAMA3B_MODEL", f"{_MDL_DIR}/mlx-community/Llama-3.2-3B-Instruct-4bit" if _MDL_DIR else "mlx-community/Llama-3.2-3B-Instruct-4bit")
QWEN27B = os.environ.get("QWEN27B_MODEL", f"{_MDL_DIR}/mlx-community/Qwen3.8-27B-8bit" if _MDL_DIR else "mlx-community/Qwen3.8-27B-8bit")

OP_CAL_CFG = dict(lam_move=0.2, lam_obs=0.2, lam_phys=3.0, lam_init=0.5, obs_bias=-0.5, move_bias=-0.5)


def _format_llama_or_qwen(tok: Any, user_msg: str, sys_msg: str | None = None) -> str:
    msgs = []
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})
    msgs.append({"role": "user", "content": user_msg})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_tomi(smoke_only: bool = False) -> Dict[str, Any]:
    items = json.loads(TOMI_PATH.read_text())
    print(f"\n=== (A) External Zero-Shot ToMi Transfer (n={5 if smoke_only else len(items)}) ===", flush=True)
    # Build exact OP-compatible rows: join scenes with '\n\n' so extract_op_softir_item sees each sentence as a scene!
    # Also rewrite question to match OP_Q_PAT: "place <Agent> would look to find the <obj>?"
    op_compat = []
    for it in items:
        op_compat.append({
            "narrative": "\n\n".join(it["scenes"]),
            "raw_narrative": it["premise"],
            "question": f"Which place {it['agent']} would look to find the {it['obj']}?",
            "orig_question": it["question"],
            "choices": it["choices"],
            "answer_index": it["answer_index"],
            "belief_type": it["belief_type"],
        })

    model, tok = lm_load(QWEN17B)
    cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}
    ab_ids = [cand_map["A"], cand_map["B"]]
    greedy = make_sampler(temp=0.0)
    sys_dir = "You are a precise reading comprehension solver. Output ONLY ONE single capital letter (A or B)."
    sys_symb = (
        "Use Symbolic Chain-of-Thought: "
        "(1) Extract key entities, events, and explicit rules as symbolic predicates. "
        "(2) Check constraints step by step against each choice. "
        "(3) End with exactly 'Answer: X' where X is the single capital letter."
    )

    if smoke_only:
        for i in [0, 1, 2, 100, 101]:
            row = op_compat[i]
            ir = extract_op_softir_item(model, tok, row, cand_map)
            sc_objs = [SceneBeliefPotential.from_dict(s) for s in ir["scenes"]]
            p_def = solve_temporal_epistemic_belief(sc_objs, ir["choices"])[0]
            p_cal = solve_temporal_epistemic_belief(sc_objs, ir["choices"], **OP_CAL_CFG)[0]
            p_h, st = hard_state_epistemic_belief(sc_objs, ir["choices"])
            # Direct
            pr_d = format_chat_prompt(tok, make_mc_prompt(row["raw_narrative"], row["orig_question"], row["choices"], cot=False), sys_dir)
            probs_d = next_token_probs(model, tok, pr_d, ["A", "B"], ab_ids)
            p_dir = 0 if probs_d["A"] >= probs_d["B"] else 1
            active_idx = [s["scene_idx"] for s in ir["scenes"] if s["active"]]
            print(f"  [SMOKE {i} {row['belief_type']}] choices={row['choices']} gold={row['answer_index']} | active={active_idx} | Dir={p_dir} Hard={p_h}({st}) Def={p_def} Cal={p_cal}", flush=True)
            for s in ir["scenes"]:
                if s["active"]:
                    print(f"     s{s['scene_idx']}: phys={ {k: round(v,2) for k,v in s['phys_probs'].items()} } obs={ {k: round(v,2) for k,v in s['obs_probs'].items()} }", flush=True)
        del model, tok; mx.clear_cache(); gc.collect()
        return {"smoke": True}

    cache = json.loads(TOMI_CACHE.read_text()) if TOMI_CACHE.exists() else {}
    t0 = time.perf_counter()
    for i, row in enumerate(op_compat):
        if str(i) in cache:
            continue
        ir = extract_op_softir_item(model, tok, row, cand_map)
        sc_objs = [SceneBeliefPotential.from_dict(s) for s in ir["scenes"]]
        ts = time.perf_counter()
        p_def = solve_temporal_epistemic_belief(sc_objs, ir["choices"])[0]
        def_ms = 1000.0 * (time.perf_counter() - ts)
        p_cal = solve_temporal_epistemic_belief(sc_objs, ir["choices"], **OP_CAL_CFG)[0]
        p_hard, h_st = hard_state_epistemic_belief(sc_objs, ir["choices"])

        # Direct
        td = time.perf_counter()
        pr_d = format_chat_prompt(tok, make_mc_prompt(row["raw_narrative"], row["orig_question"], row["choices"], cot=False), sys_dir)
        probs_d = next_token_probs(model, tok, pr_d, ["A", "B"], ab_ids)
        dir_ms = 1000.0 * (time.perf_counter() - td)
        p_dir = 0 if probs_d["A"] >= probs_d["B"] else 1

        # Zero-Shot CoT (320 tok)
        tc = time.perf_counter()
        pr_c = format_chat_prompt(tok, make_mc_prompt(row["raw_narrative"], row["orig_question"], row["choices"], cot=True))
        gen_c = generate(model, tok, prompt=pr_c, max_tokens=320, sampler=greedy, verbose=False)
        cot_ms = 1000.0 * (time.perf_counter() - tc)
        p_cot = parse_mc_answer(gen_c, 2)
        cot_fb = p_cot is None
        if p_cot is None:
            p_cot = p_dir

        # SymbCoT (512 tok)
        ts2 = time.perf_counter()
        opts = "\n".join(f"{LETTERS[k]}) {c}" for k, c in enumerate(row["choices"]))
        u_sy = f"Story:\n{row['raw_narrative']}\n\nQuestion: {row['orig_question']}\nChoices:\n{opts}\n\nSolve Step 1 -> Step 2 -> Step 3."
        gen_s = generate(model, tok, prompt=format_chat_prompt(tok, u_sy, sys_symb), max_tokens=512, sampler=greedy, verbose=False)
        sy_ms = 1000.0 * (time.perf_counter() - ts2)
        p_sy = parse_mc_answer(gen_s, 2)
        sy_fb = p_sy is None
        if p_sy is None:
            p_sy = p_dir

        cache[str(i)] = {
            "belief_type": row["belief_type"], "gold": row["answer_index"],
            "extract_ms": round(float(ir.get("extract_ms", 0.0)), 2),
            "solve_ms": round(def_ms, 4),
            "direct": {"pred": int(p_dir), "ms": round(dir_ms, 1)},
            "cot": {"pred": int(p_cot), "ms": round(cot_ms, 1), "fb": bool(cot_fb)},
            "symbcot": {"pred": int(p_sy), "ms": round(sy_ms, 1), "fb": bool(sy_fb)},
            "hard": {"pred": int(p_hard), "status": h_st},
            "soft_def": {"pred": int(p_def)},
            "soft_cal": {"pred": int(p_cal)},
        }
        if (i + 1) % 25 == 0 or i + 1 == len(op_compat):
            save_json(TOMI_CACHE, cache)
            d_ok = sum(cache[str(j)]["direct"]["pred"] == cache[str(j)]["gold"] for j in range(i + 1))
            sd_ok = sum(cache[str(j)]["soft_def"]["pred"] == cache[str(j)]["gold"] for j in range(i + 1))
            sc_ok = sum(cache[str(j)]["soft_cal"]["pred"] == cache[str(j)]["gold"] for j in range(i + 1))
            print(f"  [ToMi {i+1}/200] ({time.perf_counter()-t0:.1f}s) Dir={100*d_ok/(i+1):.1f}% | SoftDef={100*sd_ok/(i+1):.1f}% | SoftCal={100*sc_ok/(i+1):.1f}%", flush=True)

    del model, tok; mx.clear_cache(); gc.collect()

    # Aggregate All / False-Belief / True-Belief
    def _agg(idxs: List[int]) -> Dict[str, Any]:
        g = [cache[str(j)]["gold"] for j in idxs]
        ref_p = [cache[str(j)]["soft_def"]["pred"] for j in idxs]
        methods = {}
        for m in ("direct", "cot", "symbcot", "hard", "soft_def", "soft_cal"):
            ps = [cache[str(j)][m]["pred"] for j in idxs]
            corr = [int(a == b) for a, b in zip(ps, g)]
            mean, lo, hi = bootstrap_ci(corr)
            entry = {
                "n": len(g), "correct": sum(corr),
                "accuracy": round(mean, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
            }
            if m in ("direct", "cot", "symbcot"):
                entry["mean_ms"] = round(float(np.mean([cache[str(j)][m]["ms"] for j in idxs])), 1)
            if m in ("cot", "symbcot"):
                entry["fb_count"] = sum(int(cache[str(j)][m]["fb"]) for j in idxs)
            if m == "hard":
                entry["conflict_rate"] = round(float(np.mean([bool(cache[str(j)]["hard"]["status"]) for j in idxs])), 4)
            if m != "soft_def":
                entry["mcnemar_vs_soft_def"] = exact_mcnemar_p(ref_p, ps, g)
            methods[m] = entry
        return methods

    fb_ids = [j for j in range(len(op_compat)) if cache[str(j)]["belief_type"] == "false_belief"]
    tb_ids = [j for j in range(len(op_compat)) if cache[str(j)]["belief_type"] == "true_belief"]
    res = {
        "n": len(op_compat),
        "extract_offline_ms": round(float(np.mean([cache[str(j)]["extract_ms"] for j in range(len(op_compat))])), 1),
        "online_solve_ms": round(float(np.mean([cache[str(j)]["solve_ms"] for j in range(len(op_compat))])), 4),
        "all_200": _agg(list(range(len(op_compat)))),
        "false_belief_100": _agg(fb_ids),
        "true_belief_100": _agg(tb_ids),
    }
    print("\n  -> ToMi ALL (n=200):", {k: f"{100*v['accuracy']:.1f}%" for k, v in res["all_200"].items()}, flush=True)
    print("  -> ToMi FB  (n=100):", {k: f"{100*v['accuracy']:.1f}%" for k, v in res["false_belief_100"].items()}, flush=True)
    print("  -> ToMi TB  (n=100):", {k: f"{100*v['accuracy']:.1f}%" for k, v in res["true_belief_100"].items()}, flush=True)
    return res


def run_mm_cot1024_cluster() -> Dict[str, Any]:
    print("\n=== (B) MM CoT-1024 Per-Item Preds -> 107-Pair Cluster CI & p_cl ===", flush=True)
    mm_rows = load_musr_rows("murder_mystery.csv")
    base_full = json.loads((CACHE_DIR / "musr_baselines_full.json").read_text())
    mm_ir = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())

    if MM_COT1024_CACHE.exists():
        saved = json.loads(MM_COT1024_CACHE.read_text())
    else:
        trunc_ids = [i for i in range(16, len(mm_rows)) if base_full["mm"][str(i)]["cot"].get("truncated", False)]
        model, tok = lm_load(QWEN17B)
        greedy = make_sampler(temp=0.0)
        preds = {str(i): int(base_full["mm"][str(i)]["cot"]["pred"]) for i in range(16, len(mm_rows))}
        lats = {str(i): float(base_full["mm"][str(i)]["cot"]["ms"]) for i in range(16, len(mm_rows))}
        t0 = time.perf_counter()
        new_trunc = new_fb = 0
        for j, idx in enumerate(trunc_ids):
            r = mm_rows[idx]
            pr = format_chat_prompt(tok, make_mc_prompt(r["narrative"], r["question"], r["choices"], cot=True))
            ts = time.perf_counter()
            gen = generate(model, tok, prompt=pr, max_tokens=1024, sampler=greedy, verbose=False)
            lats[str(idx)] = 1000.0 * (time.perf_counter() - ts)
            parsed = parse_mc_answer(gen, len(r["choices"]))
            if parsed is None:
                new_fb += 1
                parsed = base_full["mm"][str(idx)]["direct"]["pred"]
            if len(tok.encode(gen, add_special_tokens=False)) >= 1016:
                new_trunc += 1
            preds[str(idx)] = int(parsed)
            if (j + 1) % 10 == 0 or j + 1 == len(trunc_ids):
                print(f"  [MM CoT-1024] {j+1}/{len(trunc_ids)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del model, tok; mx.clear_cache(); gc.collect()
        saved = {"preds": preds, "lats": lats, "new_trunc": new_trunc, "new_fb": new_fb}
        save_json(MM_COT1024_CACHE, saved)

    golds = [mm_rows[i]["answer_index"] for i in range(16, len(mm_rows))]
    cot_preds = [int(saved["preds"][str(i)]) for i in range(16, len(mm_rows))]
    sb_preds = [solve_unreliable_narrator_whodunit(mm_ir[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_ir[str(i)]["claims"]], lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5)[0] for i in range(16, len(mm_rows))]
    pm, cl = {}, []
    for i in range(16, len(mm_rows)):
        cl.append(pm.setdefault(tuple(sorted(mm_rows[i]["choices"])), len(pm)))
    cis, ps = cluster_bootstrap_acc_and_paired_p({"SoftBus_Cal": sb_preds, "CoT_1024": cot_preds}, golds, cl, "SoftBus_Cal")
    mc = exact_mcnemar_p(sb_preds, cot_preds, golds)
    res = {
        "n": len(golds), "n_clusters": len(pm),
        "correct": sum(a == b for a, b in zip(cot_preds, golds)),
        "accuracy": round(float(np.mean([a == b for a, b in zip(cot_preds, golds)])), 4),
        "cluster_ci95": cis["CoT_1024"],
        "cluster_p_vs_softbus_cal": ps["CoT_1024"],
        "mcnemar_vs_softbus_cal": mc,
        "mean_ms": round(float(np.mean([saved["lats"][str(i)] for i in range(16, len(mm_rows))])), 1),
        "new_trunc": saved["new_trunc"], "new_fb": saved["new_fb"],
    }
    print(f"  -> MM CoT-1024: {res['correct']}/234 ({100*res['accuracy']:.1f}%) CI={res['cluster_ci95']} p_cl={res['cluster_p_vs_softbus_cal']} p_mc={mc['p_two_sided']:.4f}", flush=True)
    return res


def run_op_120_cross_backbone() -> Dict[str, Any]:
    print("\n=== (C) Expanded OP Cross-Backbone & 27B-8bit Direct: n=60 -> n=120 (16..135) ===", flush=True)
    op_rows = load_musr_rows("object_placements.csv")
    op_ir_17 = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text())
    cb = json.loads((RESULTS_DIR / "gate1_cross_backbone_summary.json").read_text())
    base_full = json.loads((CACHE_DIR / "musr_baselines_full.json").read_text())

    extra_idx = list(range(76, 136))  # +60 items (15 more unique stories) -> 120 total (30 clusters)
    all_idx = list(range(16, 136))
    cache = json.loads(OP120_CACHE.read_text()) if OP120_CACHE.exists() else {}

    # 1. Llama-3.2-3B-Instruct-4bit on ALL 16..135? Direct/Def/Cal/Hard (only 60 extra -> cache all 120 cleanly!)
    if "llama_op_120" not in cache:
        print("  Loading Llama-3.2-3B-Instruct-4bit for OP 16..135...", flush=True)
        model, tok = lm_load(LLAMA3B)
        cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}
        # Check dev_cal from gate1_cross_backbone_summary
        dev_cal_raw = cb["secondary_family"]["tasks"]["op"].get("dev_cal", {})
        llama_cfg = dev_cal_raw.get("cfg", OP_CAL_CFG) if isinstance(dev_cal_raw, dict) else OP_CAL_CFG
        sys_dir = "You are a precise reading comprehension solver. Output ONLY ONE single capital letter."
        preds_d, preds_h, preds_def, preds_cal, lats_d = [], [], [], [], []
        t0 = time.perf_counter()
        for j, idx in enumerate(all_idx):
            r = op_rows[idx]
            L = len(r["choices"]); lets = LETTERS[:L]; ids = [cand_map[l] for l in lets]
            pr = _format_llama_or_qwen(tok, make_mc_prompt(r["narrative"], r["question"], r["choices"], cot=False), sys_dir)
            td = time.perf_counter()
            probs = next_token_probs(model, tok, pr, lets, ids)
            lats_d.append(1000.0 * (time.perf_counter() - td))
            preds_d.append(int(np.argmax([probs[l] for l in lets])))
            ir = extract_op_softir_item(model, tok, r, cand_map)
            sc = [SceneBeliefPotential.from_dict(s) for s in ir["scenes"]]
            preds_h.append(int(hard_state_epistemic_belief(sc, ir["choices"])[0]))
            preds_def.append(int(solve_temporal_epistemic_belief(sc, ir["choices"])[0]))
            preds_cal.append(int(solve_temporal_epistemic_belief(sc, ir["choices"], **llama_cfg)[0]))
            if (j + 1) % 30 == 0:
                print(f"    [Llama OP] {j+1}/120 ({time.perf_counter()-t0:.1f}s)", flush=True)
        del model, tok; mx.clear_cache(); gc.collect()
        cache["llama_op_120"] = {"direct": preds_d, "hard": preds_h, "soft_def": preds_def, "soft_cal": preds_cal, "direct_ms": lats_d, "cal_cfg": llama_cfg}
        save_json(OP120_CACHE, cache)

    # 2. Qwen3.8-27B-8bit Direct on extra 76..135 (merge with saved 16..75!)
    if "qwen27b_op_120" not in cache:
        print("  Loading Qwen3.8-27B-8bit for OP extra 76..135 (60 items)...", flush=True)
        model, tok = lm_load(QWEN27B)
        cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F"]}
        sys_dir = "You are a precise reading comprehension solver. Output ONLY ONE single capital letter."
        preds_ex, lats_ex = [], []
        t0 = time.perf_counter()
        for j, idx in enumerate(extra_idx):
            r = op_rows[idx]
            L = len(r["choices"]); lets = LETTERS[:L]; ids = [cand_map[l] for l in lets]
            pr = format_chat_prompt(tok, make_mc_prompt(r["narrative"], r["question"], r["choices"], cot=False), sys_dir)
            td = time.perf_counter()
            probs = next_token_probs(model, tok, pr, lets, ids)
            lats_ex.append(1000.0 * (time.perf_counter() - td))
            preds_ex.append(int(np.argmax([probs[l] for l in lets])))
            if (j + 1) % 15 == 0:
                print(f"    [27B OP] {j+1}/60 ({time.perf_counter()-t0:.1f}s)", flush=True)
        del model, tok; mx.clear_cache(); gc.collect()
        preds_120 = list(cb["qwen27b_direct"]["op"]["preds"]) + preds_ex
        mean_ms = round(0.5 * (float(cb["qwen27b_direct"]["op"]["mean_ms"]) + float(np.mean(lats_ex))), 1)
        cache["qwen27b_op_120"] = {"preds": preds_120, "mean_ms": mean_ms, "extra_ms": lats_ex}
        save_json(OP120_CACHE, cache)

    # Cluster-bootstrap summary on n=120 (30 unique stories)
    golds = [op_rows[i]["answer_index"] for i in all_idx]
    hs, cl = {}, []
    for i in all_idx:
        cl.append(hs.setdefault(_nar_hash(op_rows[i]["narrative"]), len(hs)))
    q17_dir = [int(base_full["op"][str(i)]["direct"]["pred"]) for i in all_idx]
    q17_cot = [int(base_full["op"][str(i)]["cot"]["pred"]) for i in all_idx]
    q17_sb = [solve_temporal_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_ir_17[str(i)]["scenes"]], op_ir_17[str(i)]["choices"], **OP_CAL_CFG)[0] for i in all_idx]
    pmap = {
        "Qwen17B_Direct": q17_dir,
        "Qwen17B_CoT": q17_cot,
        "Qwen17B_SoftBus_Cal": q17_sb,
        "Llama3B_Direct": cache["llama_op_120"]["direct"],
        "Llama3B_Hard": cache["llama_op_120"]["hard"],
        "Llama3B_SoftBus_Def": cache["llama_op_120"]["soft_def"],
        "Llama3B_SoftBus_Cal": cache["llama_op_120"]["soft_cal"],
        "Qwen27B_Direct": cache["qwen27b_op_120"]["preds"],
    }
    cis, ps_vs_27b = cluster_bootstrap_acc_and_paired_p(pmap, golds, cl, "Qwen27B_Direct")
    _, ps_vs_l_dir = cluster_bootstrap_acc_and_paired_p(pmap, golds, cl, "Llama3B_Direct")
    methods = {}
    for k, v in pmap.items():
        methods[k] = {
            "n": 120, "correct": sum(a == b for a, b in zip(v, golds)),
            "accuracy": round(float(np.mean([a == b for a, b in zip(v, golds)])), 4),
            "cluster_ci95": cis[k],
            "cluster_p_vs_27b": ps_vs_27b.get(k),
            "mcnemar_vs_27b": exact_mcnemar_p(v, pmap["Qwen27B_Direct"], golds) if k != "Qwen27B_Direct" else None,
        }
    methods["Llama3B_Direct"]["mean_ms"] = round(float(np.mean(cache["llama_op_120"]["direct_ms"])), 1)
    methods["Qwen27B_Direct"]["mean_ms"] = cache["qwen27b_op_120"]["mean_ms"]
    methods["Llama3B_SoftBus_Def"]["cluster_p_vs_llama_dir"] = ps_vs_l_dir["Llama3B_SoftBus_Def"]
    methods["Llama3B_SoftBus_Def"]["mcnemar_vs_llama_dir"] = exact_mcnemar_p(pmap["Llama3B_SoftBus_Def"], pmap["Llama3B_Direct"], golds)

    print("  -> OP n=120 (30 clusters):", {k: f"{100*v['accuracy']:.1f}% {v['cluster_ci95']}" for k, v in methods.items()}, flush=True)
    return {"n": 120, "n_clusters": len(hs), "methods": methods}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-tomi", action="store_true")
    ap.add_argument("--part", choices=["all", "tomi", "cot1024", "op120"], default="all")
    args = ap.parse_args()

    if args.smoke_tomi:
        run_tomi(smoke_only=True)
        return

    out_p = RESULTS_DIR / "gate4_tomi_and_scale.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    if args.part in ("all", "tomi"):
        out["tomi_zeroshot_200"] = run_tomi(smoke_only=False)
        save_json(out_p, out)
    if args.part in ("all", "cot1024"):
        out["mm_cot1024_cluster"] = run_mm_cot1024_cluster()
        save_json(out_p, out)
    if args.part in ("all", "op120"):
        out["op_120_cross_backbone"] = run_op_120_cross_backbone()
        save_json(out_p, out)
    print(f"\n[OK] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
