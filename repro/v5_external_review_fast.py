#!/usr/bin/env python3
"""Temporal SoftBus v5 Step 1: Zero-LLM Fast External Review Experiments (M2 + m1).

1. M2 — Multi-Resample Dev Calibration Stability (5 random 16-item story/pair-disjoint draws)
   + 5-Fold Story/Pair-Disjoint Nested CV across ALL 756 MuSR stories (OP 256, MM 250, TA 250).
   Also isolates exact MM accuracy from setting ONLY lam_uniq=1e6 (zero lie tuning!).

2. m1 — Feature-Matched `No-Graph + Soft-IR` Controls (3 seeds: 2026, 2027, 2028; 4-fold disjoint CV)
   giving non-graph baselines the EXACT same calibrated Soft-IR features as Hybrid Cartridge:
     - OP (n=256, 64 stories) : NoGraph_SeqConv+SoftIR (~1.14 MB FP16) & SoftIR-only SeqConv (~0.07 MB)
     - MM (n=250, 115 pairs)  : NoGraph_MLP+SoftIR (~1.01 MB FP16)
     - TA (n=250, 250 stories): NoGraph_ChoiceMLP+SoftIR (~1.01 MB FP16)
   Reports exact 3-seed mean±std AND pooled 3-seed paired cluster-bootstrap p_cl vs Hybrid Cartridge.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_learned_cartridge_gate1 import (
    MM_H_PATH,
    OP_H_PATH,
    TA_H_PATH,
    TemporalMMHybridCartridge,
    TemporalOPCartridge,
    TemporalTACartridge,
    _nar_hash,
    mm_energy,
    op_soft_energy,
    ta_energy,
)
from repro.v2_musr_gate0 import CACHE_DIR, RESULTS_DIR, load_musr_rows, save_json
from repro.v2_musr_gate1 import cluster_bootstrap_acc_and_paired_p
from repro.v4_fast_controls_and_stats import _count_fp16_mb, _sin_pe, pooled_multiseed_cluster_stats
from temporal_softbus import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
    solve_team_allocation_soft_energy,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)

SEEDS = [2026, 2027, 2028]


# ---------------------------------------------------------------------------
# 1. M2 — Multi-Resample Dev Stability & 5-Fold Disjoint Nested CV
# ---------------------------------------------------------------------------

def _precompute_grid_matrix(
    n_items: int,
    cfgs: List[Dict[str, Any]],
    solver_fn,
    golds: Sequence[int],
) -> np.ndarray:
    """Return bool matrix (n_cfgs, n_items) of exact correctness."""
    mat = np.zeros((len(cfgs), n_items), dtype=np.int8)
    for ci, cfg in enumerate(cfgs):
        for i in range(n_items):
            mat[ci, i] = int(solver_fn(i, cfg) == golds[i])
    return mat


def _eval_resamples_and_nested(
    name: str,
    mat: np.ndarray,
    cluster_ids: Sequence[int],
    n_dev_clusters: int,
    cfgs: List[Dict[str, Any]],
    default_idx: int,
    n_resamples: int = 5,
    n_folds: int = 5,
) -> Dict[str, Any]:
    uniq = sorted(set(int(c) for c in cluster_ids))
    c2i = {c: [] for c in uniq}
    for i, c in enumerate(cluster_ids):
        c2i[int(c)].append(i)

    # (a) 5 random disjoint 16-item-equivalent dev resamples
    resamp = []
    for sd in range(n_resamples):
        rng = np.random.default_rng(1000 + sd)
        perm = rng.permutation(uniq)
        dev_c = set(int(x) for x in perm[:n_dev_clusters])
        dev_i = [i for c in dev_c for i in c2i[c]]
        tst_i = [i for c in uniq if c not in dev_c for i in c2i[c]]
        dev_scores = mat[:, dev_i].mean(axis=1)
        best_c = int(np.argmax(dev_scores))
        tst_acc = float(mat[best_c, tst_i].mean())
        def_acc = float(mat[default_idx, tst_i].mean())
        resamp.append({
            "seed": 1000 + sd,
            "n_dev": len(dev_i), "n_test": len(tst_i),
            "dev_best_acc": round(float(dev_scores[best_c]), 4),
            "test_acc": round(tst_acc, 4),
            "test_default_acc": round(def_acc, 4),
            "delta_vs_def_pp": round(100.0 * (tst_acc - def_acc), 2),
            "chosen_cfg": cfgs[best_c],
        })
    t_accs = np.array([r["test_acc"] for r in resamp], dtype=np.float64)

    # (b) 5-fold story/pair-disjoint Nested CV
    rng5 = np.random.default_rng(2026)
    perm5 = rng5.permutation(uniq)
    ch = len(uniq) // n_folds
    oof_cal = np.zeros(mat.shape[1], dtype=np.int32)
    oof_def = mat[default_idx].astype(np.int32)
    fold_cfgs = []
    for k in range(n_folds):
        held_c = set(int(x) for x in perm5[k * ch : (len(uniq) if k == n_folds - 1 else (k + 1) * ch)])
        tr_i = [i for c in uniq if c not in held_c for i in c2i[c]]
        va_i = [i for c in held_c for i in c2i[c]]
        tr_scores = mat[:, tr_i].mean(axis=1)
        best_c = int(np.argmax(tr_scores))
        oof_cal[va_i] = mat[best_c, va_i]
        fold_cfgs.append(cfgs[best_c])

    # Cluster bootstrap CI on nested OOF (gold=1 trick over correctness vector)
    ones = [1] * mat.shape[1]
    cis, ps = cluster_bootstrap_acc_and_paired_p(
        {"Nested_Cal": oof_cal.tolist(), "Default": oof_def.tolist()},
        ones, cluster_ids, "Nested_Cal",
    )
    out = {
        "n_total": int(mat.shape[1]),
        "n_clusters": len(uniq),
        "n_grid_configs": len(cfgs),
        "default_all_acc": round(float(oof_def.mean()), 4),
        "resamples_5": {
            "mean": round(float(t_accs.mean()), 4),
            "std": round(float(t_accs.std(ddof=1)), 4),
            "min": round(float(t_accs.min()), 4),
            "max": round(float(t_accs.max()), 4),
            "runs": resamp,
        },
        "nested_5fold": {
            "correct": int(oof_cal.sum()),
            "acc": round(float(oof_cal.mean()), 4),
            "cluster_ci95": cis["Nested_Cal"],
            "default_cluster_ci95": cis["Default"],
            "cluster_p_vs_default": ps["Default"],
            "delta_vs_default_pp": round(100.0 * float(oof_cal.mean() - oof_def.mean()), 2),
            "fold_cfgs": fold_cfgs,
        },
    }
    print(
        f"  [{name}] 5-resample test: {100*t_accs.mean():.1f}±{100*t_accs.std(ddof=1):.1f}% "
        f"(range {100*t_accs.min():.1f}–{100*t_accs.max():.1f}%) | "
        f"Nested 5-fold: {oof_cal.sum()}/{mat.shape[1]} ({100*oof_cal.mean():.1f}% {cis['Nested_Cal']}, "
        f"vs def {100*oof_def.mean():.1f}%, p_cl={ps['Default']})",
        flush=True,
    )
    return out


def run_m2_calibration_stability() -> Dict[str, Any]:
    print("\n=== 1. [M2] Multi-Resample Dev Calibration Stability & 5-Fold Nested CV ===", flush=True)
    t0 = time.perf_counter()
    op_r = load_musr_rows("object_placements.csv")
    mm_r = load_musr_rows("murder_mystery.csv")
    ta_r = load_musr_rows("team_allocation.csv")
    op_ir = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text())
    mm_ir = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_ir = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())

    # OP (64 story clusters; 4 stories = 16 items dev)
    op_objs = [[SceneBeliefPotential.from_dict(s) for s in op_ir[str(i)]["scenes"]] for i in range(len(op_r))]
    op_chs = [op_ir[str(i)]["choices"] for i in range(len(op_r))]
    op_g = [op_r[i]["answer_index"] for i in range(len(op_r))]
    oh, op_cl = {}, []
    for r in op_r:
        op_cl.append(oh.setdefault(_nar_hash(r["narrative"]), len(oh)))
    op_cfgs = [
        {"lam_move": lm, "lam_obs": lo, "lam_phys": lp, "lam_init": li, "obs_bias": b, "move_bias": b}
        for lm in (0.2, 0.4) for lo in (0.2, 0.4) for lp in (2.0, 3.0) for li in (0.0, 0.5, 1.0) for b in (0.0, -0.5)
    ]
    # Add exact default cfg
    op_def_cfg = {"lam_move": 0.4, "lam_obs": 0.4, "lam_phys": 2.0, "lam_init": 0.0, "obs_bias": 0.0, "move_bias": 0.0}
    op_def_idx = op_cfgs.index(op_def_cfg)
    op_mat = _precompute_grid_matrix(len(op_r), op_cfgs, lambda i, c: solve_temporal_epistemic_belief(op_objs[i], op_chs[i], **c)[0], op_g)
    op_out = _eval_resamples_and_nested("OP", op_mat, op_cl, 4, op_cfgs, op_def_idx)

    # MM (115 pair clusters; 8 pairs = 16 items dev)
    mm_sus = [mm_ir[str(i)]["suspects"] for i in range(len(mm_r))]
    mm_clm = [[SuspectSceneClaim.from_dict(c) for c in mm_ir[str(i)]["claims"]] for i in range(len(mm_r))]
    mm_g = [mm_r[i]["answer_index"] for i in range(len(mm_r))]
    mh, mm_cl = {}, []
    for r in mm_r:
        mm_cl.append(mh.setdefault(tuple(sorted(r["choices"])), len(mh)))
    mm_cfgs = [
        {"lam_lie_guilty": lg, "lam_lie_innocent": li, "lam_uniq": lu, "self_discount_weight": sd}
        for lg in (0.5, 1.0, 1e6) for li in (1.5, 2.0, 1e6) for lu in (1.2, 1e6) for sd in (0.0, 0.5, 1.0)
    ]
    # Default used in Table 1 MM SoftBus_Def was clipped lam_uniq=1.2, lg=0.6, li=1.8, sd=1.0 -> measure exact uncalibrated lam_uniq=1e6 separately!
    mm_def_uniq_only = sum(solve_unreliable_narrator_whodunit(mm_sus[i], mm_clm[i], lam_lie_guilty=0.6, lam_lie_innocent=1.8, lam_uniq=1e6, self_discount_weight=1.0)[0] == mm_g[i] for i in range(len(mm_r)))
    mm_def_sd05_only = sum(solve_unreliable_narrator_whodunit(mm_sus[i], mm_clm[i], lam_lie_guilty=0.6, lam_lie_innocent=1.8, lam_uniq=1e6, self_discount_weight=0.5)[0] == mm_g[i] for i in range(len(mm_r)))
    mm_def_nolie_sd05 = sum(solve_unreliable_narrator_whodunit(mm_sus[i], mm_clm[i], lam_lie_guilty=1e6, lam_lie_innocent=1e6, lam_uniq=1e6, self_discount_weight=0.5)[0] == mm_g[i] for i in range(len(mm_r)))
    mm_def_idx = mm_cfgs.index({"lam_lie_guilty": 0.5, "lam_lie_innocent": 2.0, "lam_uniq": 1.2, "self_discount_weight": 1.0})
    mm_mat = _precompute_grid_matrix(len(mm_r), mm_cfgs, lambda i, c: solve_unreliable_narrator_whodunit(mm_sus[i], mm_clm[i], **c)[0], mm_g)
    mm_out = _eval_resamples_and_nested("MM", mm_mat, mm_cl, 8, mm_cfgs, mm_def_idx)
    mm_out["uncalibrated_diagnostics_all250"] = {
        "clipped_uniq12_sd10_all250": round(float(mm_mat[mm_def_idx].mean()), 4),
        "exact_uniq1e6_sd10_all250": round(mm_def_uniq_only / len(mm_r), 4),
        "exact_uniq1e6_sd05_all250": round(mm_def_sd05_only / len(mm_r), 4),
        "exact_uniq1e6_nolie_sd05_all250": round(mm_def_nolie_sd05 / len(mm_r), 4),
    }
    print(f"  [MM uncalibrated diagnostics, n=250]: {mm_out['uncalibrated_diagnostics_all250']}", flush=True)

    # TA (250 unique stories; 16 stories dev)
    ta_objs = [TeamAllocationPotential.from_dict(ta_ir[str(i)]) for i in range(len(ta_r))]
    ta_g = [ta_r[i]["answer_index"] for i in range(len(ta_r))]
    ta_cl = list(range(len(ta_r)))
    ta_cfgs = [
        {"lam_syn": sy, "lam_skill": sk, "pair_conflict_boost": cb}
        for sy in (0.5, 1.0, 1.5) for sk in (0.5, 1.0) for cb in (0.0, 1.0)
    ]
    ta_def_idx = ta_cfgs.index({"lam_syn": 1.0, "lam_skill": 1.0, "pair_conflict_boost": 0.0})
    ta_mat = _precompute_grid_matrix(len(ta_r), ta_cfgs, lambda i, c: solve_team_allocation_soft_energy(ta_objs[i], **c)[0], ta_g)
    ta_out = _eval_resamples_and_nested("TA", ta_mat, ta_cl, 16, ta_cfgs, ta_def_idx)

    # Also test MM with fixed exact lam_uniq=1e6 (structural constraint fixed, ONLY tune lie/sd!) across 5 dev draws & 5-fold nested!
    mm_uniq_cfgs = [c for c in mm_cfgs if c["lam_uniq"] == 1e6]
    mm_uniq_mat = np.stack([mm_mat[i] for i, c in enumerate(mm_cfgs) if c["lam_uniq"] == 1e6], axis=0)
    mm_uniq_def_idx = mm_uniq_cfgs.index({"lam_lie_guilty": 0.5, "lam_lie_innocent": 2.0, "lam_uniq": 1e6, "self_discount_weight": 0.5})
    mm_uniq_out = _eval_resamples_and_nested("MM(uniq=1e6)", mm_uniq_mat, mm_cl, 8, mm_uniq_cfgs, mm_uniq_def_idx)

    print(f"  [M2 done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return {"op": op_out, "mm": mm_out, "mm_fixed_uniq1e6": mm_uniq_out, "ta": ta_out}


# ---------------------------------------------------------------------------
# 2. m1 — Feature-Matched `No-Graph + Soft-IR` Controls (3 Seeds, Pooled p_cl)
# ---------------------------------------------------------------------------

class NoGraphSeqConvSoftIR(nn.Module):
    """Order-preserving No-Graph SeqConv given BOTH frozen h_t (2048) AND calibrated Soft-IR (12)."""
    def __init__(self, d_in: int = 2060, d_hid: int = 256, n_out: int = 5, drop: float = 0.35):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hid)
        self.ln1 = nn.LayerNorm(d_hid)
        self.conv_dw = nn.Linear(3 * d_hid, 64)
        self.conv_up = nn.Linear(64, d_hid)
        self.ln2 = nn.LayerNorm(d_hid)
        self.attn = nn.Linear(d_hid, 1)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(2 * d_hid, n_out)

    def __call__(self, X: mx.array, training: bool = False) -> mx.array:
        T = X.shape[0]
        if T == 0:
            return mx.zeros((5,), dtype=mx.float32)
        z = nn.gelu(self.ln1(self.proj(X))) + 0.1 * _sin_pe(T, 256)
        pad = mx.zeros((1, z.shape[1]), dtype=mx.float32)
        zp = mx.concatenate([pad, z, pad], axis=0)
        win = mx.concatenate([zp[:-2], zp[1:-1], zp[2:]], axis=-1)
        h = self.ln2(z + self.conv_up(nn.gelu(self.conv_dw(win))))
        if training:
            h = self.drop(h)
        w = mx.softmax(self.attn(h)[:, 0], axis=0)
        pooled = mx.sum(h * w[:, None], axis=0)
        return self.head(mx.concatenate([h[-1], pooled], axis=0))


class SoftIROnlySeqConv(nn.Module):
    """Compact No-Graph SeqConv taking ONLY the 12-d Soft-IR sequence (zero hidden states)."""
    def __init__(self, d_in: int = 12, d_hid: int = 64, n_out: int = 5, drop: float = 0.25):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hid)
        self.ln1 = nn.LayerNorm(d_hid)
        self.conv = nn.Linear(3 * d_hid, d_hid)
        self.ln2 = nn.LayerNorm(d_hid)
        self.attn = nn.Linear(d_hid, 1)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(2 * d_hid, n_out)

    def __call__(self, S: mx.array, training: bool = False) -> mx.array:
        T = S.shape[0]
        if T == 0:
            return mx.zeros((5,), dtype=mx.float32)
        z = nn.gelu(self.ln1(self.proj(S))) + 0.1 * _sin_pe(T, z_dim := 64)
        pad = mx.zeros((1, z_dim), dtype=mx.float32)
        zp = mx.concatenate([pad, z, pad], axis=0)
        win = mx.concatenate([zp[:-2], zp[1:-1], zp[2:]], axis=-1)
        h = self.ln2(z + nn.gelu(self.conv(win)))
        if training:
            h = self.drop(h)
        w = mx.softmax(self.attn(h)[:, 0], axis=0)
        pooled = mx.sum(h * w[:, None], axis=0)
        return self.head(mx.concatenate([h[-1], pooled], axis=0))


class NoGraphMLPSoftIR(nn.Module):
    """Binary MM No-Graph MLP taking BOTH (h_0 - h_1) (2048) AND Soft-IR summary diff (10)."""
    def __init__(self, d_in: int = 2058, d_hid: int = 256, n_out: int = 2, drop: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(d_hid, n_out)

    def __call__(self, x: mx.array, training: bool = False) -> mx.array:
        z = nn.gelu(self.ln(self.fc1(x)))
        if training:
            z = self.drop(z)
        return self.fc2(z)


class SharedProjChoiceMLPSoftIR(nn.Module):
    """TA Assignment-aware No-Graph MLP taking BOTH choice h embeddings AND Soft-IR probs (6-d)."""
    def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(2 * d_hid + 6)
        self.drop = nn.Dropout(drop)
        self.fc_out = nn.Linear(2 * d_hid + 6, 1)

    def score_choices(self, sk_m: mx.array, pr_m: mx.array, ir_m: mx.array, training: bool = False) -> mx.array:
        z = nn.gelu(self.ln(mx.concatenate([self.fc1(sk_m), self.fc1(pr_m), ir_m], axis=-1)))
        if training:
            z = self.drop(z)
        return self.fc_out(z)[:, 0]


def run_m1_feature_matched_controls() -> Dict[str, Any]:
    print("\n=== 2. [m1] Feature-Matched No-Graph + Soft-IR Controls (3 seeds, pooled p_cl) ===", flush=True)
    t_all = time.perf_counter()
    op_rows = load_musr_rows("object_placements.csv")
    mm_rows = load_musr_rows("murder_mystery.csv")
    ta_rows = load_musr_rows("team_allocation.csv")
    op_cache = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text())
    mm_cache = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_cache = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())

    op_d = np.load(OP_H_PATH, allow_pickle=True)
    op_h = {"H": op_d["H"].astype(np.float32), "idx_map": json.loads(str(op_d["idx_map"]))}
    mm_d = np.load(MM_H_PATH, allow_pickle=True)
    mm_h = {"H": mm_d["H"].astype(np.float32), "idx_map": json.loads(str(mm_d["idx_map"]))}
    ta_d = np.load(TA_H_PATH, allow_pickle=True)
    ta_h = {
        "H_skill": ta_d["H_skill"].astype(np.float32),
        "H_pair": ta_d["H_pair"].astype(np.float32),
        "imap_s": json.loads(str(ta_d["imap_s"])),
        "imap_p": json.loads(str(ta_d["imap_p"])),
    }

    sizes = {
        "NoGraph_SeqConv_SoftIR": _count_fp16_mb(NoGraphSeqConvSoftIR()),
        "SoftIR_Only_SeqConv": _count_fp16_mb(SoftIROnlySeqConv()),
        "NoGraph_MLP_SoftIR": _count_fp16_mb(NoGraphMLPSoftIR()),
        "NoGraph_ChoiceMLP_SoftIR": _count_fp16_mb(SharedProjChoiceMLPSoftIR()),
    }
    print("  FP16 sizes (MB):", sizes, flush=True)

    # ---------------- OP ----------------
    h2s, row_story = {}, []
    for r in op_rows:
        row_story.append(h2s.setdefault(_nar_hash(r["narrative"]), len(h2s)))
    H_op, Xir_op, Sir_op = [], [], []
    for ri in range(len(op_rows)):
        it = op_cache[str(ri)]
        locs = it["choices"]
        hs, irs = [], []
        for sc in it["scenes"]:
            if not sc.get("active", False):
                continue
            hv = op_h["H"][op_h["idx_map"][f"{ri}_{sc['scene_idx']}"]]
            pvec = [float(sc["phys_probs"].get("NONE", 0.0))] + [float(sc["phys_probs"].get(c, 0.0)) for c in locs] + [0.0] * (5 - len(locs))
            ovec = [float(sc["obs_probs"].get("NONE", 0.0))] + [float(sc["obs_probs"].get(c, 0.0)) for c in locs] + [0.0] * (5 - len(locs))
            irv = np.asarray(pvec + ovec, dtype=np.float32)
            hs.append(hv); irs.append(irv)
        h_arr = np.stack(hs, axis=0) if hs else np.zeros((0, 2048), dtype=np.float32)
        ir_arr = np.stack(irs, axis=0) if irs else np.zeros((0, 12), dtype=np.float32)
        H_op.append(mx.array(h_arr))
        Sir_op.append(mx.array(ir_arr))
        Xir_op.append(mx.array(np.concatenate([h_arr, ir_arr], axis=-1) if len(h_arr) else np.zeros((0, 2060), dtype=np.float32)))
    golds_op = [int(op_cache[str(i)]["answer_index"]) for i in range(len(op_rows))]

    op_oof: Dict[str, List[List[int]]] = {k: [] for k in ("SeqConv_SoftIR", "SoftIR_Only_SeqConv", "Hybrid_Cartridge")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(h2s))
        folds = [set(int(x) for x in perm[k * 16 : (k + 1) * 16]) for k in range(4)]
        o_cs, o_so, o_hy = [0] * len(op_rows), [0] * len(op_rows), [0] * len(op_rows)
        for k, held in enumerate(folds):
            tr = [i for i in range(len(op_rows)) if row_story[i] not in held]
            va = [i for i in range(len(op_rows)) if row_story[i] in held]
            init_seed = (100 + k) if seed == 2026 else (seed * 10 + 100 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            m1 = NoGraphSeqConvSoftIR(); o1 = optim.AdamW(8e-4, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l1(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m(Xir_op[ri], True)[None, :len(op_cache[str(ri)]["choices"])], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(m1, l1)(m1); o1.update(m1, g); mx.eval(m1.parameters(), o1.state)
            for ri in va:
                lg = m1(Xir_op[ri], False)[:len(op_cache[str(ri)]["choices"])]; mx.eval(lg)
                o_cs[ri] = int(np.argmax(np.array(lg.tolist())))

            m2 = SoftIROnlySeqConv(); o2 = optim.AdamW(2e-3, weight_decay=2e-2)
            for _ in range(25):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l2(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m(Sir_op[ri], True)[None, :len(op_cache[str(ri)]["choices"])], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(m2, l2)(m2); o2.update(m2, g); mx.eval(m2.parameters(), o2.state)
            for ri in va:
                lg = m2(Sir_op[ri], False)[:len(op_cache[str(ri)]["choices"])]; mx.eval(lg)
                o_so[ri] = int(np.argmax(np.array(lg.tolist())))

            hm = TemporalOPCartridge(); ohm = optim.AdamW(5e-4, weight_decay=3e-2)
            for _ in range(6):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def lh(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-op_soft_energy(mm, op_cache[str(ri)], H_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(hm, lh)(hm); ohm.update(hm, g); mx.eval(hm.parameters(), ohm.state)
            for ri in va:
                e = op_soft_energy(hm, op_cache[str(ri)], H_op[ri], 0.20, False); mx.eval(e)
                o_hy[ri] = int(np.argmin(np.array(e.tolist())))

        op_oof["SeqConv_SoftIR"].append(o_cs)
        op_oof["SoftIR_Only_SeqConv"].append(o_so)
        op_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  OP seed={seed}: SeqConv+IR={100*np.mean([a==b for a,b in zip(o_cs,golds_op)]):.1f}% | IR-Only={100*np.mean([a==b for a,b in zip(o_so,golds_op)]):.1f}% | Hyb={100*np.mean([a==b for a,b in zip(o_hy,golds_op)]):.1f}%", flush=True)
    op_stats = pooled_multiseed_cluster_stats(op_oof, golds_op, row_story, "Hybrid_Cartridge")

    # ---------------- MM ----------------
    pm, row_pair = {}, []
    for r in mm_rows:
        row_pair.append(pm.setdefault(tuple(sorted(r["choices"])), len(pm)))
    npairs = len(pm)
    H_row_mm, base_row_mm, X_mm_ir = [], [], []
    for ri in range(len(mm_rows)):
        it = mm_cache[str(ri)]
        ps, bs, means, ir_means = [], [], [], []
        for s in it["suspects"]:
            scl = [c for c in it["claims"] if c["suspect"] == s]
            vecs = [mm_h["H"][mm_h["idx_map"][f"{ri}_{c['scene_idx']}_{s}"]] for c in scl]
            arr = np.stack(vecs, axis=0) if vecs else np.zeros((0, 2048), dtype=np.float32)
            ps.append(mx.array(arr))
            means.append(arr.mean(axis=0) if len(arr) else np.zeros(2048, dtype=np.float32))
            if scl:
                ir_rows = np.array([[float(c["speaker_is_self"])] + list(c["p_means"]) + list(c["p_motive"]) + list(c["p_opp"]) for c in scl], dtype=np.float32)
                ir_means.append(ir_rows.mean(axis=0))
                bs.append((mx.array([float(c["speaker_is_self"]) for c in scl], dtype=mx.float32), mx.array([c["p_means"] for c in scl], dtype=mx.float32), mx.array([c["p_motive"] for c in scl], dtype=mx.float32), mx.array([c["p_opp"] for c in scl], dtype=mx.float32)))
            else:
                ir_means.append(np.zeros(10, dtype=np.float32)); bs.append(None)
        H_row_mm.append(ps); base_row_mm.append(bs)
        X_mm_ir.append(np.concatenate([means[0] - means[1], ir_means[0] - ir_means[1]], axis=0))
    X_mm_ir = np.stack(X_mm_ir, axis=0)
    golds_mm = [int(mm_cache[str(i)]["answer_index"]) for i in range(len(mm_rows))]

    mm_oof: Dict[str, List[List[int]]] = {k: [] for k in ("MLP_SoftIR", "Hybrid_Cartridge")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(npairs)
        ch = max(1, npairs // 4)
        folds = [set(int(x) for x in perm[k * ch : (npairs if k == 3 else (k + 1) * ch)]) for k in range(4)]
        o_ng, o_hy = [0] * len(mm_rows), [0] * len(mm_rows)
        for k, held in enumerate(folds):
            tr = [i for i in range(len(mm_rows)) if row_pair[i] not in held]
            va = [i for i in range(len(mm_rows)) if row_pair[i] in held]
            init_seed = (200 + k) if seed == 2026 else (seed * 10 + 200 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            ng = NoGraphMLPSoftIR(); opt_ng = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_ng(m):
                        return nn.losses.cross_entropy(m(mx.array(X_mm_ir[bi]), True), mx.array([golds_mm[i] for i in bi], dtype=mx.int32), reduction="mean")
                    _, g = nn.value_and_grad(ng, l_ng)(ng); opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
            lg_v = ng(mx.array(X_mm_ir[va]), False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                o_ng[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

            hm = TemporalMMHybridCartridge(); opt_hm = optim.AdamW(4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def lh(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row_mm[ri], base_row_mm[ri], 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(hm, lh)(hm); opt_hm.update(hm, g); mx.eval(hm.parameters(), opt_hm.state)
            for ri in va:
                eh = mm_energy(hm, H_row_mm[ri], base_row_mm[ri], 0.2, False); mx.eval(eh)
                o_hy[ri] = int(np.argmin(np.array(eh.tolist())))

        mm_oof["MLP_SoftIR"].append(o_ng)
        mm_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  MM seed={seed}: MLP+IR={100*np.mean([a==b for a,b in zip(o_ng,golds_mm)]):.1f}% | Hyb={100*np.mean([a==b for a,b in zip(o_hy,golds_mm)]):.1f}%", flush=True)
    mm_stats = pooled_multiseed_cluster_stats(mm_oof, golds_mm, row_pair, "Hybrid_Cartridge")

    # ---------------- TA ----------------
    n_ta = len(ta_rows)
    s_keys_l, p_keys_l, hs_s_l, hs_p_l, c_sk_l, c_pr_l, c_ir_l = [], [], [], [], [], [], []
    for ri in range(n_ta):
        it = ta_cache[str(ri)]
        sk = sorted(it["skill_probs"].keys())
        pk = sorted(it["pair_probs"].keys())
        hs_np = np.stack([ta_h["H_skill"][ta_h["imap_s"][f"{ri}||{k}"]] for k in sk], axis=0)
        hp_np = np.stack([ta_h["H_pair"][ta_h["imap_p"][f"{ri}||{k}"]] for k in pk], axis=0)
        sk_ir = np.array([it["skill_probs"][k] for k in sk], dtype=np.float32)
        pr_ir = np.array([it["pair_probs"][k] for k in pk], dtype=np.float32)
        s_map = {k: i for i, k in enumerate(sk)}
        p_map = {k: i for i, k in enumerate(pk)}
        c_sk, c_pr, c_ir = [], [], []
        for assign in it["choices"]:
            si = [s_map[f"{p}||{r}"] for p, r in assign.items()]
            people = sorted(assign.keys())
            pi = [p_map[f"{p1}||{p2}"] for p1, p2 in combinations(people, 2) if assign[p1] == assign[p2]]
            c_sk.append(hs_np[si].mean(axis=0))
            c_pr.append(hp_np[pi].mean(axis=0) if pi else np.zeros(2048, dtype=np.float32))
            ir_s = sk_ir[si].mean(axis=0)
            ir_p = pr_ir[pi].mean(axis=0) if pi else np.zeros(3, dtype=np.float32)
            c_ir.append(np.concatenate([ir_s, ir_p], axis=0))
        s_keys_l.append(sk); p_keys_l.append(pk)
        hs_s_l.append(mx.array(hs_np)); hs_p_l.append(mx.array(hp_np))
        c_sk_l.append(mx.array(np.stack(c_sk, axis=0)))
        c_pr_l.append(mx.array(np.stack(c_pr, axis=0)))
        c_ir_l.append(mx.array(np.stack(c_ir, axis=0)))
    golds_ta = [int(ta_cache[str(i)]["answer_index"]) for i in range(n_ta)]

    ta_oof: Dict[str, List[List[int]]] = {k: [] for k in ("ChoiceMLP_SoftIR", "Hybrid_Cartridge")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ta)
        ch = n_ta // 4
        folds = [set(int(x) for x in perm[k * ch : (n_ta if k == 3 else (k + 1) * ch)]) for k in range(4)]
        o_cm, o_hy = [0] * n_ta, [0] * n_ta
        for k, held in enumerate(folds):
            tr = [i for i in range(n_ta) if i not in held]
            va = [i for i in range(n_ta) if i in held]
            init_seed = (300 + k) if seed == 2026 else (seed * 10 + 300 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            cm = SharedProjChoiceMLPSoftIR(); opt_cm = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_cm(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m.score_choices(c_sk_l[ri], c_pr_l[ri], c_ir_l[ri], True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(cm, l_cm)(cm); opt_cm.update(cm, g); mx.eval(cm.parameters(), opt_cm.state)
            for ri in va:
                sc = cm.score_choices(c_sk_l[ri], c_pr_l[ri], c_ir_l[ri], False); mx.eval(sc)
                o_cm[ri] = int(np.argmax(np.array(sc.tolist())))

            hm = TemporalTACartridge(); ohm = optim.AdamW(4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def lh(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_energy(mm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(hm, lh)(hm); ohm.update(hm, g); mx.eval(hm.parameters(), ohm.state)
            for ri in va:
                eh = ta_energy(hm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, False); mx.eval(eh)
                o_hy[ri] = int(np.argmin(np.array(eh.tolist())))

        ta_oof["ChoiceMLP_SoftIR"].append(o_cm)
        ta_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  TA seed={seed}: ChoiceMLP+IR={100*np.mean([a==b for a,b in zip(o_cm,golds_ta)]):.1f}% | Hyb={100*np.mean([a==b for a,b in zip(o_hy,golds_ta)]):.1f}%", flush=True)
    ta_stats = pooled_multiseed_cluster_stats(ta_oof, golds_ta, list(range(n_ta)), "Hybrid_Cartridge")

    print(f"  [m1 done in {time.perf_counter()-t_all:.1f}s]", flush=True)
    return {
        "model_sizes_fp16_mb": sizes,
        "object_placements": op_stats,
        "murder_mysteries": mm_stats,
        "team_allocation": ta_stats,
    }


def main() -> None:
    out = {
        "m2_calibration_stability": run_m2_calibration_stability(),
        "m1_feature_matched_softir_controls": run_m1_feature_matched_controls(),
    }
    out_p = RESULTS_DIR / "gate5_external_review_fast.json"
    save_json(out_p, out)
    print(f"\n[OK] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
