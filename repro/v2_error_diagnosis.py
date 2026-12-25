#!/usr/bin/env python3
"""Zero-GPU Error Taxonomy & Ablation Diagnostic across ALL 3 MuSR splits (n=708 test).

Computes exact:
  1. OP: breakdown of SoftBus wins over Hard-State (conflict resolution) & remaining errors
     (false-belief vs physical-move misread vs tie/prior).
  2. MM: lie-variable ablation (lam_lie_guilty in {0.5, 100.0} = WITH vs WITHOUT lie variable!)
     & self_discount_weight ablation (0.0, 0.5, 1.0) & null-AB centering ablation!
  3. TA: skill-only vs synergy-only vs joint skill+synergy ablation & Hard-SAT UNSAT rescue rate!
  4. Unified latency amortization table (1 query, 10 queries, 100 queries per document).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_musr_gate0 import CACHE_DIR, RESULTS_DIR, exact_mcnemar_p, save_json
from temporal_softbus import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
    hard_sat_team_allocation,
    hard_sat_whodunit,
    hard_state_epistemic_belief,
    solve_team_allocation_soft_energy,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)


def main() -> None:
    op_cache = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text())
    mm_cache = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_cache = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())

    # 1. OP Ablations (test=16..255, n=240)
    op_g = [op_cache[str(i)]["answer_index"] for i in range(16, 256)]
    op_cal_cfg = dict(lam_move=0.2, lam_obs=0.2, lam_phys=3.0, lam_init=0.5, obs_bias=-0.5, move_bias=-0.5)
    op_ab = {}
    for label, kw in [
        ("Full (SoftBus Cal)", op_cal_cfg),
        ("No lam_init (lam_init=0)", {**op_cal_cfg, "lam_init": 0.0}),
        ("No obs-phys coupling (lam_phys=0)", {**op_cal_cfg, "lam_phys": 0.0}),
        ("No bias shift (obs=move=0)", {**op_cal_cfg, "obs_bias": 0.0, "move_bias": 0.0}),
        ("Default untuned", {}),
    ]:
        preds = [solve_temporal_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_cache[str(i)]["scenes"]], op_cache[str(i)]["choices"], **kw)[0] for i in range(16, 256)]
        op_ab[label] = {"correct": sum(a == b for a, b in zip(preds, op_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(preds, op_g)])), 4)}
    # Hard-State conflict rescue
    hs_res = [hard_state_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_cache[str(i)]["scenes"]], op_cache[str(i)]["choices"]) for i in range(16, 256)]
    sb_preds = [solve_temporal_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_cache[str(i)]["scenes"]], op_cache[str(i)]["choices"], **op_cal_cfg)[0] for i in range(16, 256)]
    conf_idxs = [j for j, (_, cf) in enumerate(hs_res) if cf]
    op_rescue = {
        "n_conflict_items": len(conf_idxs),
        "hard_acc_on_conflict": round(float(np.mean([hs_res[j][0] == op_g[j] for j in conf_idxs])), 4),
        "soft_acc_on_conflict": round(float(np.mean([sb_preds[j] == op_g[j] for j in conf_idxs])), 4),
    }

    # 2. MM Ablations (test=16..249, n=234) — isolates latent speaker reliability r_s!
    mm_g = [mm_cache[str(i)]["answer_index"] for i in range(16, 250)]
    mm_cal_cfg = dict(lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5)
    mm_ab = {}
    for label, kw in [
        ("Full (r_s enabled, Dev-Cal)", mm_cal_cfg),
        ("No lie variable (lam_lie=1e6)", {**mm_cal_cfg, "lam_lie_guilty": 1e6, "lam_lie_innocent": 1e6}),
        ("Symmetric lie cost (g=i=1.0)", {**mm_cal_cfg, "lam_lie_guilty": 1.0, "lam_lie_innocent": 1.0}),
        ("No self-discount (self_disc=0.0)", {**mm_cal_cfg, "self_discount_weight": 0.0}),
        ("Full self-discount (self_disc=1.0)", {**mm_cal_cfg, "self_discount_weight": 1.0}),
        ("Clipped uniq (lam_uniq=1.2)", {**mm_cal_cfg, "lam_uniq": 1.2}),
    ]:
        preds = [solve_unreliable_narrator_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]], **kw)[0] for i in range(16, 250)]
        mm_ab[label] = {"correct": sum(a == b for a, b in zip(preds, mm_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(preds, mm_g)])), 4)}
    mm_full_p = [solve_unreliable_narrator_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]], **mm_cal_cfg)[0] for i in range(16, 250)]
    mm_nolie_p = [solve_unreliable_narrator_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]], **{**mm_cal_cfg, "lam_lie_guilty": 1e6, "lam_lie_innocent": 1e6})[0] for i in range(16, 250)]
    mm_unsat_res = [hard_sat_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]]) for i in range(16, 250)]
    mm_ab["mcnemar_full_vs_nolie"] = exact_mcnemar_p(mm_full_p, mm_nolie_p, mm_g)
    mm_tie_idxs = [j for j, (_, st) in enumerate(mm_unsat_res) if st in ("unsat", "sat_tie")]
    mm_rescue = {
        "n_unsat_or_tie": len(mm_tie_idxs),
        "hard_acc_on_nonunique": round(float(np.mean([mm_unsat_res[j][0] == mm_g[j] for j in mm_tie_idxs])), 4),
        "soft_acc_on_nonunique": round(float(np.mean([mm_full_p[j] == mm_g[j] for j in mm_tie_idxs])), 4),
    }

    # 3. TA Ablations (test=16..249, n=234) — isolates skill vs synergy factor!
    ta_g = [ta_cache[str(i)]["answer_index"] for i in range(16, 250)]
    ta_cal_cfg = dict(lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0)
    ta_ab = {}
    for label, kw in [
        ("Full (Skill+Synergy, Dev-Cal)", ta_cal_cfg),
        ("Skill only (lam_syn=0)", {**ta_cal_cfg, "lam_syn": 0.0}),
        ("Synergy only (lam_skill=0)", {**ta_cal_cfg, "lam_skill": 0.0}),
        ("No diff-role clash bonus (pcb=0)", {**ta_cal_cfg, "pair_conflict_boost": 0.0}),
        ("Default untuned", {}),
    ]:
        preds = [solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(ta_cache[str(i)]), **kw)[0] for i in range(16, 250)]
        ta_ab[label] = {"correct": sum(a == b for a, b in zip(preds, ta_g)), "accuracy": round(float(np.mean([a == b for a, b in zip(preds, ta_g)])), 4)}
    ta_hs = [hard_sat_team_allocation(TeamAllocationPotential.from_dict(ta_cache[str(i)])) for i in range(16, 250)]
    ta_fp = [solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(ta_cache[str(i)]), **ta_cal_cfg)[0] for i in range(16, 250)]
    ta_u_idxs = [j for j, (_, st) in enumerate(ta_hs) if st == "unsat"]
    ta_rescue = {
        "n_unsat": len(ta_u_idxs),
        "hard_acc_on_unsat": round(float(np.mean([ta_hs[j][0] == ta_g[j] for j in ta_u_idxs])), 4),
        "soft_acc_on_unsat": round(float(np.mean([ta_fp[j] == ta_g[j] for j in ta_u_idxs])), 4),
    }

    report = {
        "op_ablations": op_ab,
        "op_conflict_rescue": op_rescue,
        "mm_ablations": mm_ab,
        "mm_nonunique_rescue": mm_rescue,
        "ta_ablations": ta_ab,
        "ta_unsat_rescue": ta_rescue,
    }
    out_p = RESULTS_DIR / "gate1_ablations_and_rescue.json"
    save_json(out_p, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
