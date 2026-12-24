#!/usr/bin/env python3
"""Temporal SoftBus v4 Step 1: Fast Zero-LLM Controls & Full-Split Statistics.

1. Full n=234 isolated -delta_AB centering ablation on MM (107 pair clusters) & TA (234 stories)
   via exact softmax inversion; verifies 60/60 exact parity on slice 16..75 vs gate2_paccept_v1_fixes.json.
2. Order-preserving No-Graph controls (~1.0-1.1 MB FP16) + pooled 3-seed (2026,2027,2028)
   paired cluster-bootstrap p-values for Table 2:
     - OP (n=256, 64 story clusters): NoGraph_SeqConv (sinusoidal PE + 1D Conv k=3 + last & attn pool)
     - TA (n=250, 250 stories)     : NoGraph_ChoiceMLP (choice-specific active skill + co-assigned pair mean)
     - MM (n=250, 115 pair clusters): Reuses exact 3-seed OOF preds for pooled cluster p-values.
3. Exact cluster-bootstrap 95% CIs & paired p_cl for cached Table 3 (n=60 slice 16..75).
"""

from __future__ import annotations

import json
import math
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
    CART_OUT_DIR,
    MM_H_PATH,
    NoGraphPoolMLP,
    OP_H_PATH,
    TA_H_PATH,
    TemporalMMHybridCartridge,
    TemporalMMSinglePassCartridge,
    TemporalOPCartridge,
    TemporalTACartridge,
    _nar_hash,
    mm_energy,
    op_soft_energy,
    ta_energy,
)
from repro.v2_musr_gate0 import CACHE_DIR, RESULTS_DIR, _softmax_np, exact_mcnemar_p, load_musr_rows, save_json
from repro.v2_musr_gate1 import cluster_bootstrap_acc_and_paired_p
from repro.v3_gap_closure import TemporalOPSinglePassCartridge, op_singlepass_energy
from softbus.temporal import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
    solve_team_allocation_soft_energy,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)

SEEDS = [2026, 2027, 2028]


def _count_fp16_mb(model: nn.Module) -> float:
    from mlx.utils import tree_flatten
    n_params = sum(int(v.size) for _, v in tree_flatten(model.parameters()))
    return round(n_params * 2.0 / (1024.0 * 1024.0), 3)


def pooled_multiseed_cluster_stats(
    oof_by_seed: Dict[str, List[List[int]]],
    golds: Sequence[int],
    cluster_ids: Sequence[int],
    ref_key: str = "Hybrid_Cartridge",
    R: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact 3-seed mean±std AND pooled cluster-bootstrap 95% CI & two-sided p vs ref_key.

    Resamples narrative/pair clusters (not individual rows), keeping ALL 3 seeds for each
    sampled cluster together to respect both cross-question and cross-seed correlation.
    """
    n = len(golds)
    g_arr = np.asarray(golds, dtype=np.int32)
    uniq = sorted(set(int(c) for c in cluster_ids))
    c2i = {c: [] for c in uniq}
    for idx, c in enumerate(cluster_ids):
        c2i[int(c)].append(idx)
    c_sizes = np.array([len(c2i[c]) for c in uniq], dtype=np.float64)

    # Precompute per-cluster correctness sums averaged across seeds
    # Shape: (K_clusters,)
    c_corr: Dict[str, np.ndarray] = {}
    per_seed_acc: Dict[str, List[float]] = {}
    for m, seed_preds in oof_by_seed.items():
        n_s = len(seed_preds)
        mat = np.stack([(np.asarray(sp, dtype=np.int32) == g_arr).astype(np.float64) for sp in seed_preds], axis=0)
        per_seed_acc[m] = [round(float(mat[s].mean()), 4) for s in range(n_s)]
        row_avg = mat.mean(axis=0)
        c_corr[m] = np.array([row_avg[c2i[c]].sum() for c in uniq], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, len(uniq), size=(R, len(uniq)))
    denom = c_sizes[idx_b].sum(axis=1)
    ref_boot = c_corr[ref_key][idx_b].sum(axis=1) / denom

    out: Dict[str, Any] = {}
    for m in oof_by_seed:
        boot = c_corr[m][idx_b].sum(axis=1) / denom
        lo, hi = np.quantile(boot, [0.025, 0.975])
        s_arr = np.asarray(per_seed_acc[m], dtype=np.float64)
        entry: Dict[str, Any] = {
            "per_seed": per_seed_acc[m],
            "mean": round(float(s_arr.mean()), 4),
            "std": round(float(s_arr.std(ddof=1)) if len(s_arr) > 1 else 0.0, 4),
            "pooled_cluster_ci95": [round(float(lo), 4), round(float(hi), 4)],
        }
        if m != ref_key:
            diff = ref_boot - boot
            p_two = 2.0 * min(float(np.mean(diff >= 0.0)), float(np.mean(diff <= 0.0)))
            entry["pooled_cluster_p_vs_hybrid"] = round(min(1.0, p_two), 4)
            entry["delta_vs_hybrid_pp"] = round(100.0 * float(s_arr.mean() - np.mean(per_seed_acc[ref_key])), 2)
        out[m] = entry
    return out


# ---------------------------------------------------------------------------
# 1. Full n=234 Uncentered Ablations (MM & TA) via exact softmax inversion
# ---------------------------------------------------------------------------

def _uncenter_ftu(p_ftu: Sequence[float], sh: float) -> Tuple[float, float, float]:
    pF, pT, pU = [max(float(x), 1e-30) for x in p_ftu]
    pr = _softmax_np(np.array([np.log(pT) + sh, np.log(pF) - sh, np.log(pU)], dtype=np.float64))
    return (float(pr[1]), float(pr[0]), float(pr[2]))


def run_full_uncentered_ablations() -> Dict[str, Any]:
    print("\n=== 1. Full n=234 Isolated -delta_AB Ablation (MM & TA) ===", flush=True)
    mm_ir = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_ir = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())
    mm_r = load_musr_rows("murder_mystery.csv")
    ta_r = load_musr_rows("team_allocation.csv")
    fx = json.loads((RESULTS_DIR / "gate2_paccept_v1_fixes.json").read_text())

    mm_sh = {"means": 1.375, "motive": -1.625, "opp": -3.375}
    ta_sh = {"skill": -2.3125, "pair": -2.375}

    # MM pair clusters
    pm_map, mm_clusters, mm_golds, mm_c, mm_u = {}, [], [], [], []
    for i in range(16, len(mm_r)):
        it = mm_ir[str(i)]
        cl_c = [SuspectSceneClaim.from_dict(c) for c in it["claims"]]
        cl_u = [SuspectSceneClaim(
            c["scene_idx"], c["suspect"], c["speaker_is_self"],
            _uncenter_ftu(c["p_means"], mm_sh["means"]),
            _uncenter_ftu(c["p_motive"], mm_sh["motive"]),
            _uncenter_ftu(c["p_opp"], mm_sh["opp"]), c.get("quote", ""),
        ) for c in it["claims"]]
        mm_c.append(solve_unreliable_narrator_whodunit(it["suspects"], cl_c, lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5)[0])
        mm_u.append(solve_unreliable_narrator_whodunit(it["suspects"], cl_u, lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5)[0])
        mm_golds.append(mm_r[i]["answer_index"])
        mm_clusters.append(pm_map.setdefault(tuple(sorted(mm_r[i]["choices"])), len(pm_map)))

    # Assert exact parity on slice 16..75 vs live rerun in gate2_paccept_v1_fixes.json
    mm_u60 = sum(mm_u[k] == mm_golds[k] for k in range(60))
    mm_c60 = sum(mm_c[k] == mm_golds[k] for k in range(60))
    assert mm_u60 == fx["bias_shift_ablation_n60"]["mm_n60"]["uncentered_correct"], f"MM parity mismatch {mm_u60}"
    assert mm_c60 == fx["bias_shift_ablation_n60"]["mm_n60"]["centered_correct"], f"MM c60 mismatch {mm_c60}"

    mm_cis, mm_ps = cluster_bootstrap_acc_and_paired_p({"Centered": mm_c, "Uncentered": mm_u}, mm_golds, mm_clusters, "Centered")
    mm_mc = exact_mcnemar_p(mm_c, mm_u, mm_golds)

    # TA unique stories
    ta_clusters, ta_golds, ta_c, ta_u = [], [], [], []
    for i in range(16, len(ta_r)):
        it = ta_ir[str(i)]
        it_u = dict(it)
        it_u["skill_probs"] = {k: list(_uncenter_ftu(v, ta_sh["skill"])) for k, v in it["skill_probs"].items()}
        it_u["pair_probs"] = {k: list(_uncenter_ftu(v, ta_sh["pair"])) for k, v in it["pair_probs"].items()}
        ta_c.append(solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(it), lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0)[0])
        ta_u.append(solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(it_u), lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0)[0])
        ta_golds.append(ta_r[i]["answer_index"])
        ta_clusters.append(i)

    ta_u60 = sum(ta_u[k] == ta_golds[k] for k in range(60))
    ta_c60 = sum(ta_c[k] == ta_golds[k] for k in range(60))
    assert ta_u60 == fx["bias_shift_ablation_n60"]["ta_n60"]["uncentered_correct"], f"TA parity mismatch {ta_u60}"
    assert ta_c60 == fx["bias_shift_ablation_n60"]["ta_n60"]["centered_correct"], f"TA c60 mismatch {ta_c60}"

    ta_cis, ta_ps = cluster_bootstrap_acc_and_paired_p({"Centered": ta_c, "Uncentered": ta_u}, ta_golds, ta_clusters, "Centered")
    ta_mc = exact_mcnemar_p(ta_c, ta_u, ta_golds)

    res = {
        "parity_slice_60_verified": True,
        "mm_full": {
            "n": len(mm_golds), "n_clusters": len(pm_map),
            "centered_correct": sum(a == b for a, b in zip(mm_c, mm_golds)),
            "centered_acc": round(float(np.mean([a == b for a, b in zip(mm_c, mm_golds)])), 4),
            "centered_cluster_ci95": mm_cis["Centered"],
            "uncentered_correct": sum(a == b for a, b in zip(mm_u, mm_golds)),
            "uncentered_acc": round(float(np.mean([a == b for a, b in zip(mm_u, mm_golds)])), 4),
            "uncentered_cluster_ci95": mm_cis["Uncentered"],
            "delta_pp": round(100.0 * (sum(a == b for a, b in zip(mm_c, mm_golds)) - sum(a == b for a, b in zip(mm_u, mm_golds))) / len(mm_golds), 2),
            "mcnemar": mm_mc,
            "cluster_p": mm_ps["Uncentered"],
        },
        "ta_full": {
            "n": len(ta_golds), "n_clusters": len(ta_clusters),
            "centered_correct": sum(a == b for a, b in zip(ta_c, ta_golds)),
            "centered_acc": round(float(np.mean([a == b for a, b in zip(ta_c, ta_golds)])), 4),
            "centered_cluster_ci95": ta_cis["Centered"],
            "uncentered_correct": sum(a == b for a, b in zip(ta_u, ta_golds)),
            "uncentered_acc": round(float(np.mean([a == b for a, b in zip(ta_u, ta_golds)])), 4),
            "uncentered_cluster_ci95": ta_cis["Uncentered"],
            "delta_pp": round(100.0 * (sum(a == b for a, b in zip(ta_c, ta_golds)) - sum(a == b for a, b in zip(ta_u, ta_golds))) / len(ta_golds), 2),
            "mcnemar": ta_mc,
            "cluster_p": ta_ps["Uncentered"],
        },
    }
    print(f"  MM full n=234: Uncentered={res['mm_full']['uncentered_correct']}/234 ({100*res['mm_full']['uncentered_acc']:.1f}%) vs Centered={res['mm_full']['centered_correct']}/234 ({100*res['mm_full']['centered_acc']:.1f}%), delta={res['mm_full']['delta_pp']:+.2f} pp, p_mc={mm_mc['p_two_sided']:.4f}, p_cl={mm_ps['Uncentered']:.4f}", flush=True)
    print(f"  TA full n=234: Uncentered={res['ta_full']['uncentered_correct']}/234 ({100*res['ta_full']['uncentered_acc']:.1f}%) vs Centered={res['ta_full']['centered_correct']}/234 ({100*res['ta_full']['centered_acc']:.1f}%), delta={res['ta_full']['delta_pp']:+.2f} pp, p_mc={ta_mc['p_two_sided']:.4f}, p_cl={ta_ps['Uncentered']:.4f}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 2. Order-Preserving No-Graph Controls + Pooled 3-Seed Table 2 Significance
# ---------------------------------------------------------------------------

def _sin_pe(T: int, d: int) -> mx.array:
    pos = np.arange(T, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, d, 2, dtype=np.float32) * (-math.log(10000.0) / d))
    pe = np.zeros((T, d), dtype=np.float32)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return mx.array(pe)


class NoGraphSeqConv(nn.Module):
    """Order-preserving temporal No-Graph control (~1.09 MB FP16) for OP.

    Takes active scene sequence [h_0, ..., h_{T-1}] (2048-d), projects to 256-d,
    adds sinusoidal PE, applies depthwise 1D conv (k=3) + pointwise mix + residual,
    then scores 5 choices from concat(last_state, attention_pool).
    """
    def __init__(self, d_in: int = 2048, d_hid: int = 256, n_out: int = 5, drop: float = 0.35):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hid)
        self.ln1 = nn.LayerNorm(d_hid)
        self.conv_dw = nn.Linear(3 * d_hid, 64)  # lightweight temporal mixing bottleneck (stays ~1.1 MB FP16!)
        self.conv_up = nn.Linear(64, d_hid)
        self.ln2 = nn.LayerNorm(d_hid)
        self.attn = nn.Linear(d_hid, 1)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(2 * d_hid, n_out)

    def __call__(self, H: mx.array, training: bool = False) -> mx.array:
        T = H.shape[0]
        if T == 0:
            return mx.zeros((5,), dtype=mx.float32)
        z = nn.gelu(self.ln1(self.proj(H)))  # (T, d_hid)
        z = z + 0.1 * _sin_pe(T, z.shape[1])
        # Pad ends and build 3-tap temporal window
        pad = mx.zeros((1, z.shape[1]), dtype=mx.float32)
        zp = mx.concatenate([pad, z, pad], axis=0)
        win = mx.concatenate([zp[:-2], zp[1:-1], zp[2:]], axis=-1)  # (T, 3*d_hid)
        h = self.ln2(z + self.conv_up(nn.gelu(self.conv_dw(win))))
        if training:
            h = self.drop(h)
        w = mx.softmax(self.attn(h)[:, 0], axis=0)
        pooled = mx.sum(h * w[:, None], axis=0)
        last = h[-1]
        return self.head(mx.concatenate([last, pooled], axis=0))


class NoGraphChoiceMLP(nn.Module):
    """Assignment-aware No-Graph control (~1.05 MB FP16) for TA.

    Scores each candidate assignment H_c directly from concat(mean_skill_H_c, mean_coassigned_pair_H_c),
    WITHOUT unary/synergy factor-graph decomposition or tropical energy summation.
    """
    def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.35):
        super().__init__()
        self.fc_sk = nn.Linear(d_in, d_hid)
        self.fc_pr = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(2 * d_hid)
        self.drop = nn.Dropout(drop)
        self.fc_out = nn.Linear(2 * d_hid, 1)

    def score_choices(self, sk_means: mx.array, pr_means: mx.array, training: bool = False) -> mx.array:
        # sk_means, pr_means: (C, 2048)
        z = nn.gelu(self.ln(mx.concatenate([self.fc_sk(sk_means), self.fc_pr(pr_means)], axis=-1)))
        if training:
            z = self.drop(z)
        return self.fc_out(z)[:, 0]


def run_order_preserving_and_pooled_table2() -> Dict[str, Any]:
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

    print(f"\n=== 2. Order-Preserving No-Graph Controls & Pooled 3-Seed Table 2 ===", flush=True)
    print(f"  Model FP16 sizes: NoGraphSeqConv={_count_fp16_mb(NoGraphSeqConv()):.3f} MB | NoGraphChoiceMLP={_count_fp16_mb(NoGraphChoiceMLP()):.3f} MB", flush=True)
    print(f"  Note: NoGraphSeqConv uses 3-tap temporal conv bottleneck; check size <= 2.2 MB FP16", flush=True)

    # Check if NoGraphSeqConv exceeds 1.2 MB FP16 -> shrink d_hid? No, keep d_hid=256 only if ~1.1 MB; check exact size!
    # Wait: 2048*256=524k params = 1.00 MB FP16; 3*256*64=49k = 0.09 MB; 64*256=16k = 0.03 MB -> total ~1.13 MB FP16!
    # NoGraphChoiceMLP: 2*2048*256 = 1.05M params = 2.0 MB FP16! Better: share proj fc1(2048->256) across sk & pr -> 1.00 MB FP16 EXACTLY parameter-matched!

    class SharedProjChoiceMLP(nn.Module):
        def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.35):
            super().__init__()
            self.fc1 = nn.Linear(d_in, d_hid)
            self.ln = nn.LayerNorm(2 * d_hid)
            self.drop = nn.Dropout(drop)
            self.fc_out = nn.Linear(2 * d_hid, 1)

        def score_choices(self, sk_means: mx.array, pr_means: mx.array, training: bool = False) -> mx.array:
            z = nn.gelu(self.ln(mx.concatenate([self.fc1(sk_means), self.fc1(pr_means)], axis=-1)))
            if training:
                z = self.drop(z)
            return self.fc_out(z)[:, 0]

    print(f"  Using parameter-matched SharedProjChoiceMLP={_count_fp16_mb(SharedProjChoiceMLP()):.3f} MB FP16", flush=True)
    t_all = time.perf_counter()

    # ---------------- OP ----------------
    h2s, row_story = {}, []
    for r in op_rows:
        row_story.append(h2s.setdefault(_nar_hash(r["narrative"]), len(h2s)))
    H_row_op, H_mean_op = [], []
    for ri in range(len(op_rows)):
        it = op_cache[str(ri)]
        vecs = [op_h["H"][op_h["idx_map"][f"{ri}_{sc['scene_idx']}"]] for sc in it["scenes"] if sc.get("active", False)]
        arr = np.stack(vecs, axis=0) if vecs else np.zeros((0, 2048), dtype=np.float32)
        H_row_op.append(mx.array(arr))
        H_mean_op.append(arr.mean(axis=0) if len(arr) else np.zeros(2048, dtype=np.float32))
    X_mean_op = np.stack(H_mean_op, axis=0)
    golds_op = [int(op_cache[str(i)]["answer_index"]) for i in range(len(op_rows))]
    zs_op = [solve_temporal_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_cache[str(i)]["scenes"]], op_cache[str(i)]["choices"])[0] for i in range(len(op_rows))]

    op_oof: Dict[str, List[List[int]]] = {k: [] for k in ("ZS_SoftBus_Def", "NoGraph_MLP", "NoGraph_SeqConv", "SinglePass_Cartridge", "Hybrid_Cartridge")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(h2s))
        folds = [set(int(x) for x in perm[k * 16 : (k + 1) * 16]) for k in range(4)]
        o_ng, o_sc, o_sp, o_hy = [0] * len(op_rows), [0] * len(op_rows), [0] * len(op_rows), [0] * len(op_rows)
        for k, held in enumerate(folds):
            tr = [i for i in range(len(op_rows)) if row_story[i] not in held]
            va = [i for i in range(len(op_rows)) if row_story[i] in held]
            init_seed = (100 + k) if seed == 2026 else (seed * 10 + 100 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            ng = NoGraphPoolMLP(2048, 256, 5, 0.35); opt_ng = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_ng(m):
                        lg = m(mx.array(X_mean_op[bi]), training=True)
                        return mx.mean(mx.stack([nn.losses.cross_entropy(lg[j : j + 1, :len(op_cache[str(ri)]["choices"])], mx.array([golds_op[ri]], dtype=mx.int32))[0] for j, ri in enumerate(bi)]))
                    _, g = nn.value_and_grad(ng, l_ng)(ng); opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
            lg_v = ng(mx.array(X_mean_op[va]), training=False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                o_ng[ri] = int(np.argmax(np.array(lg_v[j, :len(op_cache[str(ri)]["choices"])].tolist())))

            sc_m = NoGraphSeqConv(2048, 256, 5, 0.35); opt_sc = optim.AdamW(8e-4, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_sc(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m(H_row_op[ri], True)[None, :len(op_cache[str(ri)]["choices"])], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(sc_m, l_sc)(sc_m); opt_sc.update(sc_m, g); mx.eval(sc_m.parameters(), opt_sc.state)
            for ri in va:
                lg = sc_m(H_row_op[ri], False)[:len(op_cache[str(ri)]["choices"])]; mx.eval(lg)
                o_sc[ri] = int(np.argmax(np.array(lg.tolist())))

            sp = TemporalOPSinglePassCartridge(); opt_sp = optim.AdamW(5e-4, weight_decay=3e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl_sp(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-op_singlepass_energy(mm, op_cache[str(ri)], H_row_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(sp, bl_sp)(sp); opt_sp.update(sp, g); mx.eval(sp.parameters(), opt_sp.state)
            for ri in va:
                e = op_singlepass_energy(sp, op_cache[str(ri)], H_row_op[ri], 0.20, False); mx.eval(e)
                o_sp[ri] = int(np.argmin(np.array(e.tolist())))

            hm = TemporalOPCartridge(); opt_hm = optim.AdamW(5e-4, weight_decay=3e-2)
            for _ in range(6):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl_hm(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-op_soft_energy(mm, op_cache[str(ri)], H_row_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(hm, bl_hm)(hm); opt_hm.update(hm, g); mx.eval(hm.parameters(), opt_hm.state)
            for ri in va:
                e = op_soft_energy(hm, op_cache[str(ri)], H_row_op[ri], 0.20, False); mx.eval(e)
                o_hy[ri] = int(np.argmin(np.array(e.tolist())))

        op_oof["ZS_SoftBus_Def"].append(zs_op)
        op_oof["NoGraph_MLP"].append(o_ng)
        op_oof["NoGraph_SeqConv"].append(o_sc)
        op_oof["SinglePass_Cartridge"].append(o_sp)
        op_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  OP seed={seed}: SeqConv={100*np.mean([a==b for a,b in zip(o_sc,golds_op)]):.1f}% | Hyb={100*np.mean([a==b for a,b in zip(o_hy,golds_op)]):.1f}%", flush=True)

    op_stats = pooled_multiseed_cluster_stats(op_oof, golds_op, row_story, "Hybrid_Cartridge")

    # ---------------- MM ----------------
    pm, row_pair = {}, []
    for r in mm_rows:
        row_pair.append(pm.setdefault(tuple(sorted(r["choices"])), len(pm)))
    npairs = len(pm)
    H_row_mm, base_row_mm, X_diff_mm = [], [], []
    for ri in range(len(mm_rows)):
        it = mm_cache[str(ri)]
        ps, bs, means = [], [], []
        for s in it["suspects"]:
            scl = [c for c in it["claims"] if c["suspect"] == s]
            vecs = [mm_h["H"][mm_h["idx_map"][f"{ri}_{c['scene_idx']}_{s}"]] for c in scl]
            arr = np.stack(vecs, axis=0) if vecs else np.zeros((0, 2048), dtype=np.float32)
            ps.append(mx.array(arr))
            means.append(arr.mean(axis=0) if len(arr) else np.zeros(2048, dtype=np.float32))
            bs.append((mx.array([float(c["speaker_is_self"]) for c in scl], dtype=mx.float32), mx.array([c["p_means"] for c in scl], dtype=mx.float32), mx.array([c["p_motive"] for c in scl], dtype=mx.float32), mx.array([c["p_opp"] for c in scl], dtype=mx.float32)) if scl else None)
        H_row_mm.append(ps); base_row_mm.append(bs); X_diff_mm.append(means[0] - means[1])
    X_diff_mm = np.stack(X_diff_mm, axis=0)
    golds_mm = [int(mm_cache[str(i)]["answer_index"]) for i in range(len(mm_rows))]
    zs_mm = [solve_unreliable_narrator_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]])[0] for i in range(len(mm_rows))]

    mm_oof: Dict[str, List[List[int]]] = {k: [] for k in ("ZS_SoftBus_Def", "NoGraph_MLP", "SinglePass_Cartridge", "Hybrid_Cartridge")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(npairs)
        ch = max(1, npairs // 4)
        folds = [set(int(x) for x in perm[k * ch : (npairs if k == 3 else (k + 1) * ch)]) for k in range(4)]
        o_ng, o_sp, o_hy = [0] * len(mm_rows), [0] * len(mm_rows), [0] * len(mm_rows)
        for k, held in enumerate(folds):
            tr = [i for i in range(len(mm_rows)) if row_pair[i] not in held]
            va = [i for i in range(len(mm_rows)) if row_pair[i] in held]
            init_seed = (200 + k) if seed == 2026 else (seed * 10 + 200 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            ng = NoGraphPoolMLP(2048, 256, 2, 0.35); opt_ng = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_ng(m):
                        return nn.losses.cross_entropy(m(mx.array(X_diff_mm[bi]), True), mx.array([golds_mm[i] for i in bi], dtype=mx.int32), reduction="mean")
                    _, g = nn.value_and_grad(ng, l_ng)(ng); opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
            lg_v = ng(mx.array(X_diff_mm[va]), False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                o_ng[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

            sp = TemporalMMSinglePassCartridge(); opt_sp = optim.AdamW(4e-4, weight_decay=5e-2)
            hm = TemporalMMHybridCartridge(); opt_hm = optim.AdamW(4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bls(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row_mm[ri], None, 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0] for ri in bi]))
                    def blh(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row_mm[ri], base_row_mm[ri], 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, gs = nn.value_and_grad(sp, bls)(sp); opt_sp.update(sp, gs)
                    _, gh = nn.value_and_grad(hm, blh)(hm); opt_hm.update(hm, gh)
                    mx.eval(sp.parameters(), opt_sp.state, hm.parameters(), opt_hm.state)
            for ri in va:
                es = mm_energy(sp, H_row_mm[ri], None, 0.2, False)
                eh = mm_energy(hm, H_row_mm[ri], base_row_mm[ri], 0.2, False)
                mx.eval(es, eh)
                o_sp[ri] = int(np.argmin(np.array(es.tolist())))
                o_hy[ri] = int(np.argmin(np.array(eh.tolist())))

        mm_oof["ZS_SoftBus_Def"].append(zs_mm)
        mm_oof["NoGraph_MLP"].append(o_ng)
        mm_oof["SinglePass_Cartridge"].append(o_sp)
        mm_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  MM seed={seed}: NG={100*np.mean([a==b for a,b in zip(o_ng,golds_mm)]):.1f}% | Hyb={100*np.mean([a==b for a,b in zip(o_hy,golds_mm)]):.1f}%", flush=True)

    mm_stats = pooled_multiseed_cluster_stats(mm_oof, golds_mm, row_pair, "Hybrid_Cartridge")

    # ---------------- TA ----------------
    n_ta = len(ta_rows)
    s_keys_l, p_keys_l, hs_s_l, hs_p_l, X_mean_ta, choice_sk_l, choice_pr_l = [], [], [], [], [], [], []
    for ri in range(n_ta):
        it = ta_cache[str(ri)]
        sk = sorted(it["skill_probs"].keys())
        pk = sorted(it["pair_probs"].keys())
        hs_np = np.stack([ta_h["H_skill"][ta_h["imap_s"][f"{ri}||{k}"]] for k in sk], axis=0)
        hp_np = np.stack([ta_h["H_pair"][ta_h["imap_p"][f"{ri}||{k}"]] for k in pk], axis=0)
        s_map = {k: i for i, k in enumerate(sk)}
        p_map = {k: i for i, k in enumerate(pk)}
        c_sk, c_pr = [], []
        for assign in it["choices"]:
            sk_idxs = [s_map[f"{p}||{r}"] for p, r in assign.items()]
            people = sorted(assign.keys())
            pr_idxs = [p_map[f"{p1}||{p2}"] for p1, p2 in combinations(people, 2) if assign[p1] == assign[p2]]
            c_sk.append(hs_np[sk_idxs].mean(axis=0))
            c_pr.append(hp_np[pr_idxs].mean(axis=0) if pr_idxs else np.zeros(2048, dtype=np.float32))
        s_keys_l.append(sk); p_keys_l.append(pk)
        hs_s_l.append(mx.array(hs_np)); hs_p_l.append(mx.array(hp_np))
        X_mean_ta.append(np.concatenate([hs_np, hp_np], axis=0).mean(axis=0))
        choice_sk_l.append(mx.array(np.stack(c_sk, axis=0)))
        choice_pr_l.append(mx.array(np.stack(c_pr, axis=0)))
    X_mean_ta = np.stack(X_mean_ta, axis=0)
    golds_ta = [int(ta_cache[str(i)]["answer_index"]) for i in range(n_ta)]
    zs_ta = [solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(ta_cache[str(i)]))[0] for i in range(n_ta)]

    ta_oof: Dict[str, List[List[int]]] = {k: [] for k in ("ZS_SoftBus_Def", "NoGraph_MLP", "NoGraph_ChoiceMLP", "SinglePass_Cartridge", "Hybrid_Cartridge")}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ta)
        ch = n_ta // 4
        folds = [set(int(x) for x in perm[k * ch : (n_ta if k == 3 else (k + 1) * ch)]) for k in range(4)]
        o_ng, o_cm, o_sp, o_hy = [0] * n_ta, [0] * n_ta, [0] * n_ta, [0] * n_ta
        for k, held in enumerate(folds):
            tr = [i for i in range(n_ta) if i not in held]
            va = [i for i in range(n_ta) if i in held]
            init_seed = (300 + k) if seed == 2026 else (seed * 10 + 300 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            ng = NoGraphPoolMLP(2048, 256, 3, 0.35); opt_ng = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_ng(m):
                        return nn.losses.cross_entropy(m(mx.array(X_mean_ta[bi]), True), mx.array([golds_ta[i] for i in bi], dtype=mx.int32), reduction="mean")
                    _, g = nn.value_and_grad(ng, l_ng)(ng); opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
            lg_v = ng(mx.array(X_mean_ta[va]), False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                o_ng[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

            cm = SharedProjChoiceMLP(2048, 256, 0.35); opt_cm = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_cm(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m.score_choices(choice_sk_l[ri], choice_pr_l[ri], True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(cm, l_cm)(cm); opt_cm.update(cm, g); mx.eval(cm.parameters(), opt_cm.state)
            for ri in va:
                sc = cm.score_choices(choice_sk_l[ri], choice_pr_l[ri], False); mx.eval(sc)
                o_cm[ri] = int(np.argmax(np.array(sc.tolist())))

            sp = TemporalTACartridge(); osp = optim.AdamW(4e-4, weight_decay=5e-2)
            hm = TemporalTACartridge(); ohm = optim.AdamW(4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bls(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_energy(mm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    def blh(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_energy(mm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, gs = nn.value_and_grad(sp, bls)(sp); osp.update(sp, gs)
                    _, gh = nn.value_and_grad(hm, blh)(hm); ohm.update(hm, gh)
                    mx.eval(sp.parameters(), osp.state, hm.parameters(), ohm.state)
            for ri in va:
                es = ta_energy(sp, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, False)
                eh = ta_energy(hm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, False)
                mx.eval(es, eh)
                o_sp[ri] = int(np.argmin(np.array(es.tolist())))
                o_hy[ri] = int(np.argmin(np.array(eh.tolist())))

        ta_oof["ZS_SoftBus_Def"].append(zs_ta)
        ta_oof["NoGraph_MLP"].append(o_ng)
        ta_oof["NoGraph_ChoiceMLP"].append(o_cm)
        ta_oof["SinglePass_Cartridge"].append(o_sp)
        ta_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  TA seed={seed}: ChoiceMLP={100*np.mean([a==b for a,b in zip(o_cm,golds_ta)]):.1f}% | Hyb={100*np.mean([a==b for a,b in zip(o_hy,golds_ta)]):.1f}%", flush=True)

    ta_stats = pooled_multiseed_cluster_stats(ta_oof, golds_ta, list(range(n_ta)), "Hybrid_Cartridge")

    print(f"  [done in {time.perf_counter()-t_all:.1f}s]", flush=True)
    return {
        "model_sizes_fp16_mb": {
            "NoGraph_SeqConv": _count_fp16_mb(NoGraphSeqConv()),
            "NoGraph_ChoiceMLP": _count_fp16_mb(SharedProjChoiceMLP()),
        },
        "object_placements": op_stats,
        "murder_mysteries": mm_stats,
        "team_allocation": ta_stats,
    }


# ---------------------------------------------------------------------------
# 3. Cached Table 3 (n=60 slice 16..75) Cluster-Bootstrap CIs & Paired p_cl
# ---------------------------------------------------------------------------

def run_table3_cluster_stats() -> Dict[str, Any]:
    print("\n=== 3. Cached Table 3 (n=60 slice 16..75) Cluster CIs & Paired p_cl ===", flush=True)
    cb = json.loads((RESULTS_DIR / "gate1_cross_backbone_summary.json").read_text())
    op_r = load_musr_rows("object_placements.csv")
    mm_r = load_musr_rows("murder_mystery.csv")
    ta_r = load_musr_rows("team_allocation.csv")
    op_ir = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text())
    mm_ir = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_ir = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())

    sl = list(range(16, 76))
    # Build clusters
    oh, op_cl = {}, []
    for i in sl:
        op_cl.append(oh.setdefault(_nar_hash(op_r[i]["narrative"]), len(oh)))
    mh, mm_cl = {}, []
    for i in sl:
        mm_cl.append(mh.setdefault(tuple(sorted(mm_r[i]["choices"])), len(mh)))
    ta_cl = list(range(60))

    sb_op = [solve_temporal_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_ir[str(i)]["scenes"]], op_ir[str(i)]["choices"], lam_move=0.2, lam_obs=0.2, lam_phys=3.0, lam_init=0.5, obs_bias=-0.5, move_bias=-0.5)[0] for i in sl]
    sb_mm = [solve_unreliable_narrator_whodunit(mm_ir[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_ir[str(i)]["claims"]], lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5)[0] for i in sl]
    sb_ta = [solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(ta_ir[str(i)]), lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0)[0] for i in sl]

    out = {}
    for tk, rows, cl, sb in (("op", op_r, op_cl, sb_op), ("mm", mm_r, mm_cl, sb_mm), ("ta", ta_r, ta_cl, sb_ta)):
        golds = [rows[i]["answer_index"] for i in sl]
        q27 = cb["qwen27b_direct"][tk]["preds"]
        pmap = {"Qwen17B_SoftBus_Cal": sb, "Qwen27B_Direct": q27}
        sec_m = cb["secondary_family"]["tasks"][tk]
        # Check if per-item preds exist in secondary_family
        for mk in ("direct", "hard", "softbus_def", "softbus_cal"):
            if mk in sec_m and isinstance(sec_m[mk], dict) and "preds" in sec_m[mk]:
                pmap[f"Llama3B_{mk}"] = sec_m[mk]["preds"]
        cis, ps = cluster_bootstrap_acc_and_paired_p(pmap, golds, cl, "Qwen17B_SoftBus_Cal")
        mc_27 = exact_mcnemar_p(sb, q27, golds)
        out[tk] = {
            "n": 60, "n_clusters": len(set(cl)),
            "cluster_ci95": cis,
            "cluster_p_vs_qwen17b_softbus": ps,
            "mcnemar_qwen17b_sb_vs_27b_dir": mc_27,
        }
        print(f"  {tk.upper()} (cl={len(set(cl))}): 1.7B-SB vs 27B-Dir -> p_cl={ps['Qwen27B_Direct']:.4f}, p_mc={mc_27['p_two_sided']:.4f}", flush=True)
    return out


def main() -> None:
    out = {
        "full_uncentered_ablation": run_full_uncentered_ablations(),
        "order_preserving_and_pooled_table2": run_order_preserving_and_pooled_table2(),
        "table3_n60_cluster_stats": run_table3_cluster_stats(),
    }
    out_p = RESULTS_DIR / "gate4_fast_controls_stats.json"
    save_json(out_p, out)
    print(f"\n[OK] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
