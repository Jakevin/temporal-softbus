#!/usr/bin/env python3
"""Gate 1 Exp 3: Cross-Backbone Transfer (Phi-4 / Llama-3.1-8B) & Qwen3.8-27B-8bit Direct Pareto.

Runs on the held-out stratified slice test=16..75 (n=60 per split) across ALL 3 MuSR tasks:
  - OP (object_placements)
  - MM (murder_mysteries)
  - TA (team_allocation)

1. Second model family transfer (try Unsloth-Phi-4-4bit; fallback Hermes-3-Llama-3.1-8B-3bit):
   Measures Direct vs Hard-State/Hard-SAT vs Temporal SoftBus (Zero-Shot Default & Dev-Cal).
2. Frontier local 27B Pareto baseline (Qwen3.8-27B-8bit Direct non-think single-token logit argmax):
   16x larger than Qwen3-1.7B; measures accuracy & mean online latency on identical n=60 slices.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import numpy as np
from mlx_lm import load as lm_load

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_musr_gate0 import (
    LETTERS,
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
    make_mc_prompt,
    next_token_probs,
    save_json,
)
from repro.v2_musr_gate1 import extract_op_item_dedup
from repro.v2_musr_team_gate1 import compute_ta_null_shifts, extract_ta_item
from temporal_softbus import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
    hard_sat_team_allocation,
    hard_sat_whodunit,
    hard_state_epistemic_belief,
    solve_team_allocation_soft_energy,
)

import os
_MDL_DIR = os.environ.get("TEMPORAL_SOFTBUS_MODEL_DIR", "")
LLAMA3B_PATH = os.environ.get("LLAMA3B_MODEL", f"{_MDL_DIR}/mlx-community/Llama-3.2-3B-Instruct-4bit" if _MDL_DIR else "mlx-community/Llama-3.2-3B-Instruct-4bit")
PHI4_PATH = os.environ.get("PHI4_MODEL", f"{_MDL_DIR}/mlx-community/Unsloth-Phi-4-4bit" if _MDL_DIR else "mlx-community/Unsloth-Phi-4-4bit")
LLAMA8B_PATH = os.environ.get("LLAMA8B_MODEL", f"{_MDL_DIR}/mlx-community/Hermes-3-Llama-3.1-8B-3bit" if _MDL_DIR else "mlx-community/Hermes-3-Llama-3.1-8B-3bit")
QWEN27B_PATH = os.environ.get("QWEN27B_MODEL", f"{_MDL_DIR}/mlx-community/Qwen3.8-27B-8bit" if _MDL_DIR else "mlx-community/Qwen3.8-27B-8bit")

SLICE_TEST = list(range(16, 76))  # n=60 held-out test
SLICE_DEV = list(range(0, 16))    # n=16 dev


def safe_chat_prompt(tok: Any, user_msg: str, sys_msg: str | None = None) -> str:
    msgs = []
    if sys_msg:
        msgs.append({"role": "system", "content": sys_msg})
    msgs.append({"role": "user", "content": user_msg})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_27b_direct(op_rows, mm_rows, ta_rows) -> Dict[str, Any]:
    print("\n=== Loading Qwen3.8-27B-8bit for Direct Pareto Baseline (n=60/task) ===", flush=True)
    model, tok = lm_load(QWEN27B_PATH)
    cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F"]}
    out: Dict[str, Any] = {}
    for task, rows in (("op", op_rows), ("mm", mm_rows), ("ta", ta_rows)):
        preds, golds, lats = [], [], []
        t0 = time.perf_counter()
        for j, idx in enumerate(SLICE_TEST):
            r = rows[idx]
            opts = LETTERS[: len(r["choices"])]
            cids = [cand_map[l] for l in opts]
            pr = safe_chat_prompt(tok, make_mc_prompt(r["narrative"], r["question"], r["choices"], cot=False))
            ts = time.perf_counter()
            probs = next_token_probs(model, tok, pr, opts, cids)
            lats.append(1000.0 * (time.perf_counter() - ts))
            preds.append(max(range(len(opts)), key=lambda i: probs[opts[i]]))
            golds.append(r["answer_index"])
            if (j + 1) % 20 == 0:
                print(f"  [27B Direct {task.upper()}] {j+1}/60 ({time.perf_counter()-t0:.1f}s)", flush=True)
        corr = [int(a == b) for a, b in zip(preds, golds)]
        acc, lo, hi = bootstrap_ci(corr)
        out[task] = {
            "n": 60, "correct": int(sum(corr)), "accuracy": round(acc, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "mean_ms": round(float(np.mean(lats)), 2),
            "preds": preds,
        }
        print(f"  -> 27B Direct {task.upper()}: {sum(corr)}/60 ({100*acc:.1f}%) | {out[task]['mean_ms']:.1f} ms", flush=True)
    del model, tok
    mx.clear_cache()
    gc.collect()
    return out


def run_secondary_family(op_rows, mm_rows, ta_rows) -> Dict[str, Any]:
    chosen_path, chosen_name = None, None
    for path, name in (
        (LLAMA3B_PATH, "Llama-3.2-3B-Instruct-4bit"),
        (PHI4_PATH, "Phi-4-14B-4bit"),
        (LLAMA8B_PATH, "Llama-3.1-8B-3bit"),
    ):
        if (Path(path) / "config.json").exists():
            chosen_path, chosen_name = path, name
            break
    if not chosen_path:
        return {"error": "No secondary backbone found"}

    print(f"\n=== Loading Second Family Backbone: {chosen_name} ===", flush=True)
    model, tok = lm_load(chosen_path)

    # Probe single-token IDs safely
    cand_map: Dict[str, int] = {}
    for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]:
        ids = tok.encode(t, add_special_tokens=False)
        if len(ids) == 1:
            cand_map[t] = int(ids[0])
        else:
            ids_sp = tok.encode(" " + t, add_special_tokens=False)
            if len(ids_sp) == 1:
                cand_map[t] = int(ids_sp[0])
            else:
                raise ValueError(f"{chosen_name} cannot single-tokenize {t!r}: {ids} / {ids_sp}")
    print(f"  Single-token IDs ({chosen_name}): {cand_map}", flush=True)

    # Temporarily patch format_chat_prompt for this backbone inside imported extractors
    import repro.v2_musr_gate0 as g0_mod
    import repro.v2_musr_gate1 as g1_mod
    import repro.v2_musr_team_gate1 as ta_mod
    orig_f0, orig_f1, orig_ft = g0_mod.format_chat_prompt, g1_mod.format_chat_prompt, ta_mod.format_chat_prompt
    g0_mod.format_chat_prompt = safe_chat_prompt
    g1_mod.format_chat_prompt = safe_chat_prompt
    ta_mod.format_chat_prompt = safe_chat_prompt

    out: Dict[str, Any] = {"model": chosen_name, "path": chosen_path, "tasks": {}}
    try:
        # 1) Direct baselines (n=60 per task)
        for task, rows in (("op", op_rows), ("mm", mm_rows), ("ta", ta_rows)):
            preds, golds, lats = [], [], []
            for idx in SLICE_TEST:
                r = rows[idx]
                opts = LETTERS[: len(r["choices"])]
                cids = [cand_map[l] for l in opts]
                pr = safe_chat_prompt(tok, make_mc_prompt(r["narrative"], r["question"], r["choices"], cot=False))
                ts = time.perf_counter()
                probs = next_token_probs(model, tok, pr, opts, cids)
                lats.append(1000.0 * (time.perf_counter() - ts))
                preds.append(max(range(len(opts)), key=lambda i: probs[opts[i]]))
                golds.append(r["answer_index"])
            corr = [int(a == b) for a, b in zip(preds, golds)]
            acc, lo, hi = bootstrap_ci(corr)
            out["tasks"][task] = {
                "direct": {"n": 60, "correct": int(sum(corr)), "accuracy": round(acc, 4), "ci95": [round(lo, 4), round(hi, 4)], "mean_ms": round(float(np.mean(lats)), 2), "preds": preds}
            }
            print(f"  [{chosen_name} Direct {task.upper()}] {sum(corr)}/60 ({100*acc:.1f}%) | {np.mean(lats):.1f}ms", flush=True)

        # 2) OP Soft-IR (dev=0..15 + test=16..75)
        phys_cache: Dict[Any, Any] = {}
        op_items = {}
        t0 = time.perf_counter()
        for idx in SLICE_DEV + SLICE_TEST:
            op_items[idx] = extract_op_item_dedup(model, tok, op_rows[idx], cand_map, phys_cache)
        op_dev = [op_items[i] for i in SLICE_DEV]
        op_test = [op_items[i] for i in SLICE_TEST]
        op_cfg, op_dacc = calibrate_op_on_dev(op_dev)
        op_def, _, op_ms = eval_op_items(op_test)
        op_cal, _, _ = eval_op_items(op_test, **op_cfg)
        op_hard = [hard_state_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in it["scenes"]], it["choices"])[0] for it in op_test]
        op_g = [it["answer_index"] for it in op_test]
        out["tasks"]["op"].update({
            "extract_s": round(time.perf_counter() - t0, 1),
            "dev_cal": {"correct": op_dacc, "n": 16, "cfg": op_cfg},
            "hard": {"correct": sum(a == b for a, b in zip(op_hard, op_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(op_hard, op_g)])), 4)},
            "soft_def": {"correct": sum(a == b for a, b in zip(op_def, op_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(op_def, op_g)])), 4)},
            "soft_cal": {"correct": sum(a == b for a, b in zip(op_cal, op_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(op_cal, op_g)])), 4), "solver_ms": round(op_ms, 3), "mcnemar_vs_direct": exact_mcnemar_p(op_cal, out["tasks"]["op"]["direct"]["preds"], op_g)},
        })
        print(f"  [{chosen_name} OP] Hard={out['tasks']['op']['hard']['correct']}/60 SoftDef={out['tasks']['op']['soft_def']['correct']}/60 SoftCal={out['tasks']['op']['soft_cal']['correct']}/60", flush=True)

        # 3) TA Soft-IR (dev=0..15 + test=16..75) — super fast (<2 min)!
        ta_shifts = compute_ta_null_shifts(model, tok, cand_map)
        ta_items = {}
        t0 = time.perf_counter()
        for idx in SLICE_DEV + SLICE_TEST:
            ta_items[idx] = extract_ta_item(model, tok, ta_rows[idx], cand_map, ta_shifts)
        dev_pots = [TeamAllocationPotential.from_dict(ta_items[i]) for i in SLICE_DEV]
        dev_g = [ta_items[i]["answer_index"] for i in SLICE_DEV]
        best_acc, best_cfg = -1, {}
        for lam_syn in (0.5, 1.0, 1.5, 2.5):
            for lam_skill in (0.5, 1.0, 1.5):
                for pcb in (0.0, 0.5, 1.0):
                    a = sum(int(solve_team_allocation_soft_energy(p, lam_syn, lam_skill, pcb)[0] == g) for p, g in zip(dev_pots, dev_g))
                    if a > best_acc:
                        best_acc, best_cfg = a, {"lam_syn": lam_syn, "lam_skill": lam_skill, "pair_conflict_boost": pcb}
        ta_test_p = [TeamAllocationPotential.from_dict(ta_items[i]) for i in SLICE_TEST]
        ta_g = [ta_items[i]["answer_index"] for i in SLICE_TEST]
        ta_def = [solve_team_allocation_soft_energy(p)[0] for p in ta_test_p]
        ta_cal = [solve_team_allocation_soft_energy(p, **best_cfg)[0] for p in ta_test_p]
        ta_hard = [hard_sat_team_allocation(p)[0] for p in ta_test_p]
        out["tasks"]["ta"].update({
            "extract_s": round(time.perf_counter() - t0, 1),
            "dev_cal": f"{best_acc}/16",
            "hard": {"correct": sum(a == b for a, b in zip(ta_hard, ta_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(ta_hard, ta_g)])), 4)},
            "soft_def": {"correct": sum(a == b for a, b in zip(ta_def, ta_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(ta_def, ta_g)])), 4)},
            "soft_cal": {"correct": sum(a == b for a, b in zip(ta_cal, ta_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(ta_cal, ta_g)])), 4), "mcnemar_vs_direct": exact_mcnemar_p(ta_cal, out["tasks"]["ta"]["direct"]["preds"], ta_g)},
        })
        print(f"  [{chosen_name} TA] Hard={out['tasks']['ta']['hard']['correct']}/60 SoftDef={out['tasks']['ta']['soft_def']['correct']}/60 SoftCal={out['tasks']['ta']['soft_cal']['correct']}/60", flush=True)

        # 4) MM Soft-IR (dev=0..15 + test=16..75)
        ab_shifts = compute_null_ab_shifts(model, tok, cand_map)
        mm_items = {}
        t0 = time.perf_counter()
        for idx in SLICE_DEV + SLICE_TEST:
            mm_items[idx] = extract_mm_softir_item(model, tok, mm_rows[idx], cand_map, ab_shifts=ab_shifts)
        mm_dev = [mm_items[i] for i in SLICE_DEV]
        mm_test = [mm_items[i] for i in SLICE_TEST]
        mm_cfg, mm_dacc = calibrate_mm_on_dev(mm_dev)
        mm_def, _, mm_ms = eval_mm_items(mm_test)
        mm_cal, _, _ = eval_mm_items(mm_test, **mm_cfg)
        mm_hard = [hard_sat_whodunit(it["suspects"], [SuspectSceneClaim.from_dict(c) for c in it["claims"]])[0] for it in mm_test]
        mm_g = [it["answer_index"] for it in mm_test]
        out["tasks"]["mm"].update({
            "extract_s": round(time.perf_counter() - t0, 1),
            "dev_cal": f"{mm_dacc}/16",
            "hard": {"correct": sum(a == b for a, b in zip(mm_hard, mm_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(mm_hard, mm_g)])), 4)},
            "soft_def": {"correct": sum(a == b for a, b in zip(mm_def, mm_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(mm_def, mm_g)])), 4)},
            "soft_cal": {"correct": sum(a == b for a, b in zip(mm_cal, mm_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(mm_cal, mm_g)])), 4), "solver_ms": round(mm_ms, 3), "mcnemar_vs_direct": exact_mcnemar_p(mm_cal, out["tasks"]["mm"]["direct"]["preds"], mm_g)},
        })
        print(f"  [{chosen_name} MM] Hard={out['tasks']['mm']['hard']['correct']}/60 SoftDef={out['tasks']['mm']['soft_def']['correct']}/60 SoftCal={out['tasks']['mm']['soft_cal']['correct']}/60", flush=True)
    finally:
        g0_mod.format_chat_prompt = orig_f0
        g1_mod.format_chat_prompt = orig_f1
        ta_mod.format_chat_prompt = orig_ft
        del model, tok
        mx.clear_cache()
        gc.collect()
    return out


def main() -> None:
    op_rows = load_musr_rows("object_placements.csv")
    mm_rows = load_musr_rows("murder_mystery.csv")
    ta_rows = load_musr_rows("team_allocation.csv")
    out_p = RESULTS_DIR / "gate1_cross_backbone_summary.json"
    summary: Dict[str, Any] = {}
    if out_p.exists():
        summary = json.loads(out_p.read_text(encoding="utf-8"))

    if "qwen27b_direct" not in summary:
        summary["qwen27b_direct"] = run_27b_direct(op_rows, mm_rows, ta_rows)
        save_json(out_p, summary)

    if "secondary_family" not in summary:
        summary["secondary_family"] = run_secondary_family(op_rows, mm_rows, ta_rows)
        save_json(out_p, summary)

    print(f"\n[OK] Saved cross-backbone & 27B summary -> {out_p}")


if __name__ == "__main__":
    main()
