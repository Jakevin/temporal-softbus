#!/usr/bin/env python3
"""Targeted Empirical Fixes for /p-accept v1 Review Gaps (TemporalSoftBus v2):

1. Re-run the 50 truncated MM Zero-Shot CoT items (from gate1_musr_full_summary) with
   max_tokens=1024 (greedy temp=0.0) so CoT truncation critique is completely closed!
2. Run external SymbCoT-style structured symbolic prompting baseline (Qwen3-1.7B,
   max_tokens=512, greedy) on held-out n=60 slices of OP, MM, TA (16..75).
3. Run isolated uncentered (no null-passage A/B shift) Soft-IR ablation on MM n=60
   and TA n=60 so Table 4 reports exact empirical bias-shift delta for ALL 3 tasks!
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
from mlx_lm import generate, load as lm_load
from mlx_lm.sample_utils import make_sampler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_musr_gate0 import (
    CACHE_DIR,
    LETTERS,
    QWEN17B,
    RESULTS_DIR,
    exact_mcnemar_p,
    extract_mm_softir_item,
    format_chat_prompt,
    get_single_token_id,
    load_musr_rows,
    make_mc_prompt,
    parse_mc_answer,
    save_json,
)
from repro.v2_musr_team_gate1 import extract_ta_item
from temporal_softbus import (
    SuspectSceneClaim,
    TeamAllocationPotential,
    solve_team_allocation_soft_energy,
    solve_unreliable_narrator_whodunit,
)

SLICE_60 = list(range(16, 76))


def run_mm_cot_1024(model, tok, mm_rows) -> Dict[str, Any]:
    base_full = json.loads((CACHE_DIR / "musr_baselines_full.json").read_text())
    trunc_ids = [
        i for i in range(16, len(mm_rows))
        if base_full["mm"][str(i)]["cot"].get("truncated", False)
    ]
    print(f"=== 1. Re-running {len(trunc_ids)} truncated MM CoT items at max_tokens=1024 ===", flush=True)
    greedy = make_sampler(temp=0.0)
    fixed_preds = {i: base_full["mm"][str(i)]["cot"]["pred"] for i in range(16, len(mm_rows))}
    new_trunc = 0
    new_fb = 0
    lats = [base_full["mm"][str(i)]["cot"]["ms"] for i in range(16, len(mm_rows))]

    t0 = time.perf_counter()
    for j, idx in enumerate(trunc_ids):
        r = mm_rows[idx]
        pr = format_chat_prompt(tok, make_mc_prompt(r["narrative"], r["question"], r["choices"], cot=True))
        ts = time.perf_counter()
        gen = generate(model, tok, prompt=pr, max_tokens=1024, sampler=greedy, verbose=False)
        ms = 1000.0 * (time.perf_counter() - ts)
        parsed = parse_mc_answer(gen, len(r["choices"]))
        if parsed is None:
            new_fb += 1
            parsed = base_full["mm"][str(idx)]["direct"]["pred"]
        if len(tok.encode(gen, add_special_tokens=False)) >= 1016:
            new_trunc += 1
        fixed_preds[idx] = int(parsed)
        lats[idx - 16] = ms
        if (j + 1) % 10 == 0 or j + 1 == len(trunc_ids):
            print(f"  [MM CoT-1024] {j+1}/{len(trunc_ids)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    golds = [mm_rows[i]["answer_index"] for i in range(16, len(mm_rows))]
    preds_l = [fixed_preds[i] for i in range(16, len(mm_rows))]
    # Load SoftBus_Cal predictions from cached soft-IR
    mm_ir = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    sb_preds = [
        solve_unreliable_narrator_whodunit(
            mm_ir[str(i)]["suspects"],
            [SuspectSceneClaim.from_dict(c) for c in mm_ir[str(i)]["claims"]],
            lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5,
        )[0]
        for i in range(16, len(mm_rows))
    ]
    orig_fb = sum(int(base_full["mm"][str(i)]["cot"].get("fallback", False)) for i in range(16, len(mm_rows)))
    orig_tr = len(trunc_ids)
    res = {
        "n": len(golds),
        "orig_320_truncated": orig_tr,
        "new_1024_truncated": new_trunc,
        "new_1024_fallback": new_fb,
        "correct": sum(a == b for a, b in zip(preds_l, golds)),
        "accuracy": round(float(np.mean([a == b for a, b in zip(preds_l, golds)])), 4),
        "mean_ms": round(float(np.mean(lats)), 1),
        "mcnemar_softbus_vs_cot1024": exact_mcnemar_p(sb_preds, preds_l, golds),
    }
    print(f"  -> MM CoT-1024: {res['correct']}/{res['n']} ({100*res['accuracy']:.1f}%) trunc={orig_tr}->{new_trunc} fb={new_fb} mean_ms={res['mean_ms']}", flush=True)
    return res


def run_symbcot_n60(model, tok, op_rows, mm_rows, ta_rows) -> Dict[str, Any]:
    print("=== 2. Running External SymbCoT Baseline (n=60/task, max_tokens=512) ===", flush=True)
    greedy = make_sampler(temp=0.0)
    sys_symb = (
        "Use Symbolic Chain-of-Thought: "
        "(1) Extract key entities, events, and explicit rules as symbolic predicates. "
        "(2) Check constraints step by step against each choice. "
        "(3) End with exactly 'Answer: X' where X is the single capital letter."
    )
    out = {}
    for task, rows in (("op", op_rows), ("mm", mm_rows), ("ta", ta_rows)):
        corr, fb, trunc = 0, 0, 0
        lats = []
        t0 = time.perf_counter()
        for j, idx in enumerate(SLICE_60):
            r = rows[idx]
            opts = "\n".join(f"{LETTERS[k]}) {c}" for k, c in enumerate(r["choices"]))
            u = f"Story:\n{r['narrative']}\n\nQuestion: {r['question']}\nChoices:\n{opts}\n\nSolve Step 1 -> Step 2 -> Step 3."
            pr = format_chat_prompt(tok, u, sys_symb)
            ts = time.perf_counter()
            gen = generate(model, tok, prompt=pr, max_tokens=512, sampler=greedy, verbose=False)
            lats.append(1000.0 * (time.perf_counter() - ts))
            parsed = parse_mc_answer(gen, len(r["choices"]))
            if parsed is None:
                fb += 1
                parsed = 0
            if len(tok.encode(gen, add_special_tokens=False)) >= 508:
                trunc += 1
            corr += int(parsed == r["answer_index"])
            if (j + 1) % 20 == 0:
                print(f"  [SymbCoT {task.upper()}] {j+1}/60 ({time.perf_counter()-t0:.1f}s)", flush=True)
        out[task] = {
            "n": 60, "correct": corr, "accuracy": round(corr / 60.0, 4),
            "fallback": fb, "truncated": trunc, "mean_ms": round(float(np.mean(lats)), 1),
        }
        print(f"  -> SymbCoT {task.upper()}: {corr}/60 ({100*corr/60:.1f}%) trunc={trunc} fb={fb} ms={out[task]['mean_ms']}", flush=True)
    return out


def run_uncentered_ablation_n60(model, tok, cand_map, mm_rows, ta_rows) -> Dict[str, Any]:
    print("=== 3. Running Isolated No-Bias-Shift Ablation on MM & TA (n=60 each) ===", flush=True)
    zero_mm = {"means": 0.0, "motive": 0.0, "opp": 0.0}
    zero_ta = {"skill": 0.0, "pair": 0.0}
    mm_ir = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_ir = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())

    # MM uncentered vs centered on identical n=60 (16..75)
    mm_c_ok, mm_u_ok = 0, 0
    for idx in SLICE_60:
        it_u = extract_mm_softir_item(model, tok, mm_rows[idx], cand_map, ab_shifts=zero_mm)
        pu = solve_unreliable_narrator_whodunit(
            it_u["suspects"], [SuspectSceneClaim.from_dict(c) for c in it_u["claims"]],
            lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5,
        )[0]
        it_c = mm_ir[str(idx)]
        pc = solve_unreliable_narrator_whodunit(
            it_c["suspects"], [SuspectSceneClaim.from_dict(c) for c in it_c["claims"]],
            lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5,
        )[0]
        mm_u_ok += int(pu == mm_rows[idx]["answer_index"])
        mm_c_ok += int(pc == mm_rows[idx]["answer_index"])
    print(f"  -> MM n=60: Uncentered={mm_u_ok}/60 ({100*mm_u_ok/60:.1f}%) vs Centered={mm_c_ok}/60 ({100*mm_c_ok/60:.1f}%)", flush=True)

    # TA uncentered vs centered on identical n=60 (16..75)
    ta_c_ok, ta_u_ok = 0, 0
    for idx in SLICE_60:
        it_u = extract_ta_item(model, tok, ta_rows[idx], cand_map, shifts=zero_ta)
        pu = solve_team_allocation_soft_energy(
            TeamAllocationPotential.from_dict(it_u), lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0
        )[0]
        it_c = ta_ir[str(idx)]
        pc = solve_team_allocation_soft_energy(
            TeamAllocationPotential.from_dict(it_c), lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0
        )[0]
        ta_u_ok += int(pu == ta_rows[idx]["answer_index"])
        ta_c_ok += int(pc == ta_rows[idx]["answer_index"])
    print(f"  -> TA n=60: Uncentered={ta_u_ok}/60 ({100*ta_u_ok/60:.1f}%) vs Centered={ta_c_ok}/60 ({100*ta_c_ok/60:.1f}%)", flush=True)

    return {
        "mm_n60": {"uncentered_correct": mm_u_ok, "uncentered_acc": round(mm_u_ok / 60.0, 4), "centered_correct": mm_c_ok, "centered_acc": round(mm_c_ok / 60.0, 4), "delta_pp": round(100.0 * (mm_c_ok - mm_u_ok) / 60.0, 2)},
        "ta_n60": {"uncentered_correct": ta_u_ok, "uncentered_acc": round(ta_u_ok / 60.0, 4), "centered_correct": ta_c_ok, "centered_acc": round(ta_c_ok / 60.0, 4), "delta_pp": round(100.0 * (ta_c_ok - ta_u_ok) / 60.0, 2)},
    }


def main() -> None:
    op_rows = load_musr_rows("object_placements.csv")
    mm_rows = load_musr_rows("murder_mystery.csv")
    ta_rows = load_musr_rows("team_allocation.csv")
    out_p = RESULTS_DIR / "gate2_paccept_v1_fixes.json"

    print("=== Loading Qwen3-1.7B for /p-accept v1 review fixes ===", flush=True)
    model, tok = lm_load(QWEN17B)
    cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}

    out = {
        "mm_cot_1024": run_mm_cot_1024(model, tok, mm_rows),
        "symbcot_n60": run_symbcot_n60(model, tok, op_rows, mm_rows, ta_rows),
        "bias_shift_ablation_n60": run_uncentered_ablation_n60(model, tok, cand_map, mm_rows, ta_rows),
    }
    del model, tok
    mx.clear_cache()
    gc.collect()
    save_json(out_p, out)
    print(f"\n[OK] Saved review fixes -> {out_p}")


if __name__ == "__main__":
    main()
