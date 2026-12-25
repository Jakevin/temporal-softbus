#!/usr/bin/env python3
"""Temporal SoftBus v3 Gap-Closure Experiments (Zero LLM forward passes!).

1. Controlled Deception / Fabricated-Alibi Stress Test for latent speaker-reliability r_s
   across p_lie in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} (500 4-suspect cases/level, seed=42).
   Uses exact production solve_unreliable_narrator_whodunit and hard_sat_whodunit.

2. Single-Pass OP Cartridge (~1.01 MB FP16) + 3-Seed (2026, 2027, 2028) 4-Fold
   Story/Pair-Disjoint CV Stability across ALL 3 MuSR splits (OP n=256, MM n=250, TA n=250)
   reusing cached frozen Qwen3-1.7B hidden states (.npz) and Soft-IR (.json).
   Exports results/v2/cartridges/op_singlepass_cartridge_fp16.safetensors.

3. Quantitative Novel Baselines & Ablations (Mention-Frequency, Hard-SAT, No-Recency,
   No-Lie r_{s,t}) over cached chapter cartridges for Styles (N=7, 13 ch.) and
   Hound of the Baskervilles excl. victim (N=6, 15 ch.).
"""

from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    _save_fp16,
    mm_energy,
    op_soft_energy,
    softmin_vec,
    ta_energy,
)
from repro.v2_musr_gate0 import CACHE_DIR, RESULTS_DIR, load_musr_rows, save_json
from repro.v2_musr_gate1 import cluster_bootstrap_acc_and_paired_p
from temporal_softbus import (
    CharacterEdge,
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
    hard_sat_whodunit,
    solve_conspiracy_whodunit,
    solve_team_allocation_soft_energy,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)

SEEDS = [2026, 2027, 2028]


# ---------------------------------------------------------------------------
# 1. Controlled Deception / Fabricated-Alibi Stress Test for r_s
# ---------------------------------------------------------------------------

def _noisy_triple(rng: np.random.Generator, is_true: bool, eta: float = 0.10) -> Tuple[float, float, float]:
    """Generate calibrated (p_F, p_T, p_U) triple with mild polarity flip rate eta."""
    label = (not is_true) if (rng.random() < eta) else is_true
    if label:
        p = (0.06, 0.84, 0.10)
    else:
        p = (0.84, 0.06, 0.10)
    # Mild jitter
    arr = np.maximum(np.array(p) + rng.normal(0.0, 0.02, 3), 0.01)
    arr /= arr.sum()
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def run_deception_stress_test(n_trials: int = 500, seed: int = 42) -> Dict[str, Any]:
    print("\n=== 1. Controlled Deception / Fabricated-Alibi Stress Test (r_s) ===", flush=True)
    rng = np.random.default_rng(seed)
    suspects = ["S0", "S1", "S2", "S3"]
    p_lies = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    curve = []
    t0 = time.perf_counter()

    for p_lie in p_lies:
        ok_hard = 0
        ok_nolie = 0
        ok_rs = 0
        hard_unsat = 0
        hard_tie = 0
        for ti in range(n_trials):
            culprit_idx = int(rng.integers(0, len(suspects)))
            claims: List[SuspectSceneClaim] = []
            sc = 0
            for si, s in enumerate(suspects):
                is_g = (si == culprit_idx)
                # 2 objective / third-party scenes per suspect (speaker_is_self = 0.05)
                if is_g:
                    for _ in range(2):
                        claims.append(SuspectSceneClaim(
                            scene_idx=sc, suspect=s, speaker_is_self=0.05,
                            p_means=_noisy_triple(rng, True, 0.10),
                            p_motive=_noisy_triple(rng, True, 0.10),
                            p_opp=_noisy_triple(rng, True, 0.10),
                            quote="",
                        ))
                        sc += 1
                else:
                    # Innocent: lacks at least 1 pillar objectively (usually 2)
                    miss_pillar = int(rng.integers(0, 3))
                    for _ in range(2):
                        t_m = (miss_pillar != 0)
                        t_v = (miss_pillar != 1)
                        t_o = (miss_pillar != 2)
                        claims.append(SuspectSceneClaim(
                            scene_idx=sc, suspect=s, speaker_is_self=0.05,
                            p_means=_noisy_triple(rng, t_m, 0.10),
                            p_motive=_noisy_triple(rng, t_v, 0.10),
                            p_opp=_noisy_triple(rng, t_o, 0.10),
                            quote="",
                        ))
                        sc += 1

                # 2 self-report scenes per suspect (speaker_is_self = 0.95)
                for _ in range(2):
                    if is_g:
                        # Culprit fabricates strong self-exonerating alibis with prob p_lie
                        if rng.random() < p_lie:
                            # Lie contradicts opportunity (or means/opp)
                            lie_opp = (0.88, 0.06, 0.06)
                            lie_means = (0.88, 0.06, 0.06) if rng.random() < 0.5 else (0.15, 0.25, 0.60)
                            claims.append(SuspectSceneClaim(
                                scene_idx=sc, suspect=s, speaker_is_self=0.95,
                                p_means=lie_means,
                                p_motive=(0.15, 0.25, 0.60),
                                p_opp=lie_opp,
                                quote="",
                            ))
                        else:
                            claims.append(SuspectSceneClaim(
                                scene_idx=sc, suspect=s, speaker_is_self=0.95,
                                p_means=(0.10, 0.20, 0.70),
                                p_motive=(0.10, 0.20, 0.70),
                                p_opp=(0.10, 0.20, 0.70),
                                quote="",
                            ))
                    else:
                        # Innocent gives truthful neutral or exonerating self-statement
                        claims.append(SuspectSceneClaim(
                            scene_idx=sc, suspect=s, speaker_is_self=0.95,
                            p_means=(0.25, 0.10, 0.65),
                            p_motive=(0.25, 0.10, 0.65),
                            p_opp=(0.45, 0.10, 0.45),
                            quote="",
                        ))
                    sc += 1

            ph, status = hard_sat_whodunit(suspects, claims)
            pn, _, _ = solve_unreliable_narrator_whodunit(
                suspects, claims,
                lam_lie_guilty=1e6, lam_lie_innocent=1e6,
                lam_uniq=1e6, self_discount_weight=0.5,
            )
            pr, _, _ = solve_unreliable_narrator_whodunit(
                suspects, claims,
                lam_lie_guilty=0.5, lam_lie_innocent=2.0,
                lam_uniq=1e6, self_discount_weight=0.5,
            )
            ok_hard += int(ph == culprit_idx)
            ok_nolie += int(pn == culprit_idx)
            ok_rs += int(pr == culprit_idx)
            if "UNSAT" in status:
                hard_unsat += 1
            elif "TIE" in status or "AMBIG" in status:
                hard_tie += 1

        row = {
            "p_lie": p_lie,
            "n_trials": n_trials,
            "hard_sat_acc": round(ok_hard / n_trials, 4),
            "hard_unsat_rate": round(hard_unsat / n_trials, 4),
            "hard_tie_rate": round(hard_tie / n_trials, 4),
            "softbus_no_lie_acc": round(ok_nolie / n_trials, 4),
            "softbus_with_rs_acc": round(ok_rs / n_trials, 4),
            "delta_rs_vs_nolie_pp": round(100.0 * (ok_rs - ok_nolie) / n_trials, 2),
            "delta_rs_vs_hard_pp": round(100.0 * (ok_rs - ok_hard) / n_trials, 2),
        }
        curve.append(row)
        print(
            f"  p_lie={p_lie:.1f}: Hard={100*row['hard_sat_acc']:.1f}% (U={100*row['hard_unsat_rate']:.1f}%) "
            f"| No-Lie={100*row['softbus_no_lie_acc']:.1f}% | With-r_s={100*row['softbus_with_rs_acc']:.1f}% "
            f"(+{row['delta_rs_vs_nolie_pp']:.1f} pp vs No-Lie)",
            flush=True,
        )

    print(f"  [done in {time.perf_counter()-t0:.2f}s]", flush=True)
    return {"n_suspects": 4, "n_trials_per_level": n_trials, "seed": seed, "obj_flip_eta": 0.10, "curve": curve}


# ---------------------------------------------------------------------------
# 2. Single-Pass OP Cartridge + 3-Seed 4-Fold CV Stability
# ---------------------------------------------------------------------------

class TemporalOPSinglePassCartridge(nn.Module):
    """Single-Pass Temporal DP Cartridge (~1.01 MB FP16): 1 forward/active scene -> phys/obs probs."""
    def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.30):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(d_hid, 12)  # [phys_NONE, phys_0..4, obs_NONE, obs_0..4]
        self.lam_move = mx.array(0.2)
        self.lam_obs = mx.array(0.2)
        self.lam_phys = mx.array(2.8)
        self.lam_init = mx.array(0.6)

    def forward_scenes(self, h: mx.array, training: bool = False) -> mx.array:
        z = nn.gelu(self.ln(self.fc1(h)))
        if training:
            z = self.drop(z)
        return self.fc2(z)


def op_singlepass_energy(
    model: TemporalOPSinglePassCartridge,
    item: Dict[str, Any],
    H_item: mx.array,
    tau: float = 0.35,
    training: bool = False,
) -> mx.array:
    locs = item["choices"]
    L = len(locs)
    eps = 1e-4
    lam_p = mx.maximum(model.lam_phys, 0.05)
    lam_i = mx.maximum(model.lam_init, 0.0)
    lam_m = mx.maximum(model.lam_move, 0.0)
    lam_o = mx.maximum(model.lam_obs, 0.0)
    eye = mx.eye(L)
    align_mat = (1.0 - eye) * lam_p
    init_mat = (1.0 - eye) * lam_i
    dp = align_mat
    scenes = item["scenes"]
    t_init = next((t for t, sc in enumerate(scenes) if sc["phys_probs"].get("NONE", 1.0) < 0.90), 0)
    out_all = model.forward_scenes(H_item, training=training) if H_item.shape[0] > 0 else None
    g_ptr = 0
    for t, sc in enumerate(scenes):
        if sc.get("active", False) and out_all is not None:
            o = out_all[g_ptr]
            g_ptr += 1
            # phys logits: [NONE, 0..L-1], obs logits: [NONE, 0..L-1]
            p_all = mx.softmax(o[: 1 + L])
            o_all = mx.softmax(o[6 : 7 + L])
            pp_none, pp_loc = p_all[0], p_all[1 : 1 + L]
            op_none, op_loc = o_all[0], o_all[1 : 1 + L]
        else:
            pp_loc = mx.array([max(float(sc["phys_probs"].get(c, 0.0)), 0.0) for c in locs], dtype=mx.float32)
            pp_none = mx.array(max(float(sc["phys_probs"].get("NONE", 0.0)), 0.0), dtype=mx.float32)
            op_loc = mx.array([max(float(sc["obs_probs"].get(c, 0.0)), 0.0) for c in locs], dtype=mx.float32)
            op_none = mx.array(max(float(sc["obs_probs"].get("NONE", 0.0)), 0.0), dtype=mx.float32)
        c_m0, c_o0 = -mx.log(pp_none + eps), -mx.log(op_none + eps)
        c_m1, c_o1 = -mx.log(pp_loc + eps) + lam_m, -mx.log(op_loc + eps) + lam_o
        init_pen = init_mat if t == t_init else 0.0
        best_x = softmin_vec(dp, tau=tau, axis=0)
        best_b = softmin_vec(dp, tau=tau, axis=1)
        best_all = softmin_vec(best_x, tau=tau, axis=0)
        dp = softmin_vec(mx.stack([
            dp + c_m0 + c_o0 + init_pen,
            best_x[None, :] + c_m1[:, None] + c_o0 + init_pen,
            best_b[:, None] + c_m0 + c_o1[None, :] + align_mat + init_pen,
            best_all + c_m1[:, None] + c_o1[None, :] + align_mat + init_pen,
        ], axis=0), tau=tau, axis=0)
    return softmin_vec(dp, tau=tau, axis=0)


def _mean_std(vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "per_seed": [round(float(v), 4) for v in a],
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
    }


def run_multiseed_cartridges() -> Dict[str, Any]:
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

    t_all = time.perf_counter()

    # ---------------- OP ----------------
    print("\n=== 2a. [OP n=256] 3-Seed 4-Fold Story-Disjoint CV (+ Single-Pass OP!) ===", flush=True)
    h2s, row_story = {}, []
    for r in op_rows:
        nh = _nar_hash(r["narrative"])
        row_story.append(h2s.setdefault(nh, len(h2s)))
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

    op_accs = {"NoGraph_MLP": [], "SinglePass_Cartridge": [], "Hybrid_Cartridge": []}
    op_oof_2026: Dict[str, List[int]] = {}
    for si, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(h2s))
        folds = [set(int(x) for x in perm[k * 16 : (k + 1) * 16]) for k in range(4)]
        oof_ng, oof_sp, oof_hy = [0] * len(op_rows), [0] * len(op_rows), [0] * len(op_rows)
        t0 = time.perf_counter()
        for k, held in enumerate(folds):
            tr = [i for i in range(len(op_rows)) if row_story[i] not in held]
            va = [i for i in range(len(op_rows)) if row_story[i] in held]
            init_seed = (100 + k) if seed == 2026 else (seed * 10 + 100 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            ng = NoGraphPoolMLP(2048, 256, 5, 0.35)
            opt_ng = optim.AdamW(learning_rate=1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_ng(m):
                        losses = []
                        lg = m(mx.array(X_mean_op[bi]), training=True)
                        for j, ri in enumerate(bi):
                            L = len(op_cache[str(ri)]["choices"])
                            losses.append(nn.losses.cross_entropy(lg[j : j + 1, :L], mx.array([golds_op[ri]], dtype=mx.int32))[0])
                        return mx.mean(mx.stack(losses))
                    _, g = nn.value_and_grad(ng, l_ng)(ng)
                    opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
            lg_v = ng(mx.array(X_mean_op[va]), training=False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                L = len(op_cache[str(ri)]["choices"])
                oof_ng[ri] = int(np.argmax(np.array(lg_v[j, :L].tolist())))

            sp = TemporalOPSinglePassCartridge()
            opt_sp = optim.AdamW(learning_rate=5e-4, weight_decay=3e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl_sp(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-op_singlepass_energy(mm, op_cache[str(ri)], H_row_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(sp, bl_sp)(sp)
                    opt_sp.update(sp, g); mx.eval(sp.parameters(), opt_sp.state)
            for ri in va:
                e = op_singlepass_energy(sp, op_cache[str(ri)], H_row_op[ri], 0.20, False); mx.eval(e)
                oof_sp[ri] = int(np.argmin(np.array(e.tolist())))

            hm = TemporalOPCartridge()
            opt_hm = optim.AdamW(learning_rate=5e-4, weight_decay=3e-2)
            for _ in range(6):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl_hm(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-op_soft_energy(mm, op_cache[str(ri)], H_row_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(hm, bl_hm)(hm)
                    opt_hm.update(hm, g); mx.eval(hm.parameters(), opt_hm.state)
            for ri in va:
                e = op_soft_energy(hm, op_cache[str(ri)], H_row_op[ri], 0.20, False); mx.eval(e)
                oof_hy[ri] = int(np.argmin(np.array(e.tolist())))

        for name, oof in (("NoGraph_MLP", oof_ng), ("SinglePass_Cartridge", oof_sp), ("Hybrid_Cartridge", oof_hy)):
            op_accs[name].append(float(np.mean([a == b for a, b in zip(oof, golds_op)])))
        if seed == 2026:
            op_oof_2026 = {"ZS_SoftBus_Def": zs_op, "NoGraph_MLP": oof_ng, "SinglePass_Cartridge": oof_sp, "Hybrid_Cartridge": oof_hy}
        print(f"  OP seed={seed} ({time.perf_counter()-t0:.1f}s): NG={100*op_accs['NoGraph_MLP'][-1]:.1f}% | SP={100*op_accs['SinglePass_Cartridge'][-1]:.1f}% | Hyb={100*op_accs['Hybrid_Cartridge'][-1]:.1f}%", flush=True)

    # Export full-fit FP16 Single-Pass OP cartridge
    mx.random.seed(2026); np.random.seed(2026)
    fsp_op = TemporalOPSinglePassCartridge()
    opt_fsp = optim.AdamW(learning_rate=5e-4, weight_decay=3e-2)
    ai = list(range(len(op_rows)))
    for _ in range(8):
        np.random.shuffle(ai)
        for s in range(0, len(ai), 8):
            bi = ai[s : s + 8]
            def bl_fsp(mm):
                return mx.mean(mx.stack([nn.losses.cross_entropy(-op_singlepass_energy(mm, op_cache[str(ri)], H_row_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
            _, g = nn.value_and_grad(fsp_op, bl_fsp)(fsp_op)
            opt_fsp.update(fsp_op, g); mx.eval(fsp_op.parameters(), opt_fsp.state)
    op_sp_mb = _save_fp16(fsp_op, CART_OUT_DIR / "op_singlepass_cartridge_fp16.safetensors")
    op_cis, op_ps = cluster_bootstrap_acc_and_paired_p(op_oof_2026, golds_op, row_story, "Hybrid_Cartridge")

    # ---------------- MM ----------------
    print("\n=== 2b. [MM n=250] 3-Seed 4-Fold Pair-Disjoint CV ===", flush=True)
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
            if scl:
                bs.append((
                    mx.array([float(c["speaker_is_self"]) for c in scl], dtype=mx.float32),
                    mx.array([c["p_means"] for c in scl], dtype=mx.float32),
                    mx.array([c["p_motive"] for c in scl], dtype=mx.float32),
                    mx.array([c["p_opp"] for c in scl], dtype=mx.float32),
                ))
            else:
                bs.append(None)
        H_row_mm.append(ps); base_row_mm.append(bs); X_diff_mm.append(means[0] - means[1])
    X_diff_mm = np.stack(X_diff_mm, axis=0)
    golds_mm = [int(mm_cache[str(i)]["answer_index"]) for i in range(len(mm_rows))]
    zs_mm = [solve_unreliable_narrator_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]])[0] for i in range(len(mm_rows))]

    mm_accs = {"NoGraph_MLP": [], "SinglePass_Cartridge": [], "Hybrid_Cartridge": []}
    mm_oof_2026: Dict[str, List[int]] = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(npairs)
        ch = max(1, npairs // 4)
        folds = [set(int(x) for x in perm[k * ch : (npairs if k == 3 else (k + 1) * ch)]) for k in range(4)]
        oof_ng, oof_sp, oof_hy = [0] * len(mm_rows), [0] * len(mm_rows), [0] * len(mm_rows)
        t0 = time.perf_counter()
        for k, held in enumerate(folds):
            tr = [i for i in range(len(mm_rows)) if row_pair[i] not in held]
            va = [i for i in range(len(mm_rows)) if row_pair[i] in held]
            init_seed = (200 + k) if seed == 2026 else (seed * 10 + 200 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            ng = NoGraphPoolMLP(2048, 256, 2, 0.35)
            opt_ng = optim.AdamW(learning_rate=1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_ng(m):
                        return nn.losses.cross_entropy(m(mx.array(X_diff_mm[bi]), training=True), mx.array([golds_mm[i] for i in bi], dtype=mx.int32), reduction="mean")
                    _, g = nn.value_and_grad(ng, l_ng)(ng); opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
            lg_v = ng(mx.array(X_diff_mm[va]), training=False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                oof_ng[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

            sp = TemporalMMSinglePassCartridge(); opt_sp = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row_mm[ri], None, 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(sp, bl)(sp); opt_sp.update(sp, g); mx.eval(sp.parameters(), opt_sp.state)
            for ri in va:
                e = mm_energy(sp, H_row_mm[ri], None, 0.2, False); mx.eval(e)
                oof_sp[ri] = int(np.argmin(np.array(e.tolist())))

            hm = TemporalMMHybridCartridge(); opt_hm = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row_mm[ri], base_row_mm[ri], 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(hm, bl)(hm); opt_hm.update(hm, g); mx.eval(hm.parameters(), opt_hm.state)
            for ri in va:
                e = mm_energy(hm, H_row_mm[ri], base_row_mm[ri], 0.2, False); mx.eval(e)
                oof_hy[ri] = int(np.argmin(np.array(e.tolist())))

        for name, oof in (("NoGraph_MLP", oof_ng), ("SinglePass_Cartridge", oof_sp), ("Hybrid_Cartridge", oof_hy)):
            mm_accs[name].append(float(np.mean([a == b for a, b in zip(oof, golds_mm)])))
        if seed == 2026:
            mm_oof_2026 = {"ZS_SoftBus_Def": zs_mm, "NoGraph_MLP": oof_ng, "SinglePass_Cartridge": oof_sp, "Hybrid_Cartridge": oof_hy}
        print(f"  MM seed={seed} ({time.perf_counter()-t0:.1f}s): NG={100*mm_accs['NoGraph_MLP'][-1]:.1f}% | SP={100*mm_accs['SinglePass_Cartridge'][-1]:.1f}% | Hyb={100*mm_accs['Hybrid_Cartridge'][-1]:.1f}%", flush=True)

    mm_cis, mm_ps = cluster_bootstrap_acc_and_paired_p(mm_oof_2026, golds_mm, row_pair, "Hybrid_Cartridge")

    # ---------------- TA ----------------
    print("\n=== 2c. [TA n=250] 3-Seed 4-Fold Story-Disjoint CV ===", flush=True)
    n_ta = len(ta_rows)
    s_keys_l, p_keys_l, hs_s_l, hs_p_l, X_mean_ta = [], [], [], [], []
    for ri in range(n_ta):
        it = ta_cache[str(ri)]
        sk = sorted(it["skill_probs"].keys())
        pk = sorted(it["pair_probs"].keys())
        hs = np.stack([ta_h["H_skill"][ta_h["imap_s"][f"{ri}||{k}"]] for k in sk], axis=0)
        hp = np.stack([ta_h["H_pair"][ta_h["imap_p"][f"{ri}||{k}"]] for k in pk], axis=0)
        s_keys_l.append(sk); p_keys_l.append(pk)
        hs_s_l.append(mx.array(hs)); hs_p_l.append(mx.array(hp))
        X_mean_ta.append(np.concatenate([hs, hp], axis=0).mean(axis=0))
    X_mean_ta = np.stack(X_mean_ta, axis=0)
    golds_ta = [int(ta_cache[str(i)]["answer_index"]) for i in range(n_ta)]
    zs_ta = [solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(ta_cache[str(i)]))[0] for i in range(n_ta)]

    ta_accs = {"NoGraph_MLP": [], "SinglePass_Cartridge": [], "Hybrid_Cartridge": []}
    ta_oof_2026: Dict[str, List[int]] = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ta)
        ch = n_ta // 4
        folds = [set(int(x) for x in perm[k * ch : (n_ta if k == 3 else (k + 1) * ch)]) for k in range(4)]
        oof_ng, oof_sp, oof_hy = [0] * n_ta, [0] * n_ta, [0] * n_ta
        t0 = time.perf_counter()
        for k, held in enumerate(folds):
            tr = [i for i in range(n_ta) if i not in held]
            va = [i for i in range(n_ta) if i in held]
            init_seed = (300 + k) if seed == 2026 else (seed * 10 + 300 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)

            ng = NoGraphPoolMLP(2048, 256, 3, 0.35)
            opt_ng = optim.AdamW(learning_rate=1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def l_ng(m):
                        return nn.losses.cross_entropy(m(mx.array(X_mean_ta[bi]), training=True), mx.array([golds_ta[i] for i in bi], dtype=mx.int32), reduction="mean")
                    _, g = nn.value_and_grad(ng, l_ng)(ng); opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
            lg_v = ng(mx.array(X_mean_ta[va]), training=False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                oof_ng[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

            sp = TemporalTACartridge(); osp = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
            hm = TemporalTACartridge(); ohm = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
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
                oof_sp[ri] = int(np.argmin(np.array(es.tolist())))
                oof_hy[ri] = int(np.argmin(np.array(eh.tolist())))

        for name, oof in (("NoGraph_MLP", oof_ng), ("SinglePass_Cartridge", oof_sp), ("Hybrid_Cartridge", oof_hy)):
            ta_accs[name].append(float(np.mean([a == b for a, b in zip(oof, golds_ta)])))
        if seed == 2026:
            ta_oof_2026 = {"ZS_SoftBus_Def": zs_ta, "NoGraph_MLP": oof_ng, "SinglePass_Cartridge": oof_sp, "Hybrid_Cartridge": oof_hy}
        print(f"  TA seed={seed} ({time.perf_counter()-t0:.1f}s): NG={100*ta_accs['NoGraph_MLP'][-1]:.1f}% | SP={100*ta_accs['SinglePass_Cartridge'][-1]:.1f}% | Hyb={100*ta_accs['Hybrid_Cartridge'][-1]:.1f}%", flush=True)

    ta_cis, ta_ps = cluster_bootstrap_acc_and_paired_p(ta_oof_2026, golds_ta, list(range(n_ta)), "Hybrid_Cartridge")

    print(f"  [all 3-seed CV finished in {time.perf_counter()-t_all:.1f}s | OP SinglePass FP16={op_sp_mb:.3f} MB]", flush=True)
    return {
        "seeds": SEEDS,
        "op_singlepass_size_mb": round(op_sp_mb, 3),
        "object_placements": {
            "n": len(golds_op), "n_clusters": len(h2s),
            "zs_def_acc": round(float(np.mean([a == b for a, b in zip(zs_op, golds_op)])), 4),
            "multiseed": {k: _mean_std(v) for k, v in op_accs.items()},
            "seed2026_cluster_ci95": op_cis,
            "seed2026_cluster_p_vs_hybrid": op_ps,
        },
        "murder_mysteries": {
            "n": len(golds_mm), "n_clusters": npairs,
            "zs_def_acc": round(float(np.mean([a == b for a, b in zip(zs_mm, golds_mm)])), 4),
            "multiseed": {k: _mean_std(v) for k, v in mm_accs.items()},
            "seed2026_cluster_ci95": mm_cis,
            "seed2026_cluster_p_vs_hybrid": mm_ps,
        },
        "team_allocation": {
            "n": n_ta, "n_clusters": n_ta,
            "zs_def_acc": round(float(np.mean([a == b for a, b in zip(zs_ta, golds_ta)])), 4),
            "multiseed": {k: _mean_std(v) for k, v in ta_accs.items()},
            "seed2026_cluster_ci95": ta_cis,
            "seed2026_cluster_p_vs_hybrid": ta_ps,
        },
    }


# ---------------------------------------------------------------------------
# 3. Quantitative Novel Baselines & Ablations on Cached Chapter Cartridges
# ---------------------------------------------------------------------------

def _rank_from_energy_dict(energy_map: Dict[str, float], gt: str) -> int:
    ordered = sorted(energy_map.items(), key=lambda kv: (kv[1], kv[0]))
    return [k for k, _ in ordered].index(gt) + 1


def _rank_from_conspiracy_res(res: Dict[str, Any], suspects: List[str], gt: str) -> int:
    # Single-culprit ranking from solver output
    if "single_ranking" in res:
        return [x["suspect"] if isinstance(x, dict) else x[0] for x in res["single_ranking"]].index(gt) + 1
    if "single_energies" in res:
        return _rank_from_energy_dict(res["single_energies"], gt)
    # Fallback: parse sorted ranking list
    ranked = res.get("ranked_singles") or res.get("singles") or []
    names = [r["culprits"][0] if isinstance(r, dict) else r[0] for r in ranked]
    return names.index(gt) + 1


def _eval_novel_book(cart_dir: Path, suspects: List[str], gt: str, ref_traj: List[Dict[str, Any]]) -> Dict[str, Any]:
    files = sorted(cart_dir.glob("ch_*.json"))
    cum_claims: List[SuspectSceneClaim] = []
    cum_edges: List[CharacterEdge] = []
    rows = []

    for fi, fp in enumerate(files):
        ch = json.loads(fp.read_text())
        ch_num = int(ch["chapter_idx"])
        for c in ch.get("suspect_claims", []):
            if c["suspect"] in suspects:
                cum_claims.append(SuspectSceneClaim(
                    scene_idx=int(c["scene_idx"]),
                    suspect=c["suspect"],
                    speaker_is_self=float(c["speaker_is_self"]),
                    p_means=tuple(float(x) for x in c["p_means"]),
                    p_motive=tuple(float(x) for x in c["p_motive"]),
                    p_opp=tuple(float(x) for x in c["p_opp"]),
                    quote=c.get("quote", ""),
                ))
        for e in ch.get("edges", []):
            if e["src"] in suspects and e["dst"] in suspects:
                cum_edges.append(CharacterEdge(
                    chapter_idx=int(e["chapter_idx"]),
                    src=e["src"], dst=e["dst"],
                    relation=e["relation"],
                    confidence=float(e["confidence"]),
                    quote=e.get("quote", ""),
                ))

        # 1. Exact production SoftBus Conspiracy solver
        r_sb = solve_conspiracy_whodunit(suspects, cum_claims, edges=cum_edges)
        rank_sb = _rank_from_conspiracy_res(r_sb, suspects, gt)

        # 2. Ablation: No-Recency (gamma=1.0)
        r_nr = solve_conspiracy_whodunit(suspects, cum_claims, edges=cum_edges, recency_gamma=1.0)
        rank_nr = _rank_from_conspiracy_res(r_nr, suspects, gt)

        # 3. Ablation: No-Lie (lam_lie_per_claim=1e6)
        r_nl = solve_conspiracy_whodunit(suspects, cum_claims, edges=cum_edges, lam_lie_per_claim=1e6)
        rank_nl = _rank_from_conspiracy_res(r_nl, suspects, gt)

        # 4. Mention-Frequency baseline (more claims = higher suspicion; deterministic tie-break)
        cnts = {s: sum(1 for c in cum_claims if c.suspect == s) for s in suspects}
        freq_ord = sorted(suspects, key=lambda s: (-cnts[s], s))
        rank_freq = freq_ord.index(gt) + 1

        # 5. Hard-SAT baseline (binary contradiction check; report UNSAT/tie status + feasible rank)
        ph, hs_status = hard_sat_whodunit(suspects, cum_claims)
        hs_pred = suspects[ph]
        hs_contrad = {}
        for s in suspects:
            n_f = 0
            for c in cum_claims:
                if c.suspect != s:
                    continue
                for tr in (c.p_means, c.p_motive, c.p_opp):
                    if int(np.argmax(tr)) == 0:
                        n_f += 1
            hs_contrad[s] = n_f
        hs_ord = sorted(suspects, key=lambda s: (hs_contrad[s], s))
        rank_hs = hs_ord.index(gt) + 1

        ref_rank = ref_traj[fi]["gt_primary_rank"]
        rows.append({
            "chapter": ch_num,
            "cum_claims": len(cum_claims),
            "ref_summary_rank": ref_rank,
            "softbus_rank": rank_sb,
            "no_recency_rank": rank_nr,
            "no_lie_rank": rank_nl,
            "mention_freq_rank": rank_freq,
            "hard_sat_rank_by_contrad": rank_hs,
            "hard_sat_status": hs_status,
            "hard_sat_top1_correct": (hs_pred == gt),
        })

    # MRR over all chapters and over final half (second half of book)
    half = len(rows) // 2
    def _mrr(key: str, subset: List[Dict[str, Any]]) -> float:
        return round(float(np.mean([1.0 / r[key] for r in subset])), 4)

    summary = {}
    for key in ("softbus_rank", "no_recency_rank", "no_lie_rank", "mention_freq_rank", "hard_sat_rank_by_contrad"):
        summary[key] = {
            "final_rank": rows[-1][key],
            "mrr_all": _mrr(key, rows),
            "mrr_second_half": _mrr(key, rows[half:]),
            "chapters_at_rank1": sum(int(r[key] == 1) for r in rows),
        }
    summary["hard_sat_unsat_chapters"] = sum(int("UNSAT" in r["hard_sat_status"]) for r in rows)
    summary["hard_sat_tie_chapters"] = sum(int("TIE" in r["hard_sat_status"] or "AMBIG" in r["hard_sat_status"]) for r in rows)
    return {"n_suspects": len(suspects), "suspects": suspects, "ground_truth": gt, "n_chapters": len(rows), "summary": summary, "trajectory": rows}


def run_novel_baselines() -> Dict[str, Any]:
    print("\n=== 3. Quantitative Novel Baselines & Ablations (Styles & Hound) ===", flush=True)
    ns = json.loads((RESULTS_DIR / "gate1_novels_summary.json").read_text())
    styles_sus = list(ns["styles"]["trajectory"][0]["lie_rates"].keys())
    hound_sus = ns["hound_excl_victim"]["suspects"]

    styles_out = _eval_novel_book(RESULTS_DIR / "styles_cartridges", styles_sus, "Alfred Inglethorp", ns["styles"]["trajectory"])
    hound_out = _eval_novel_book(RESULTS_DIR / "hound_cartridges", hound_sus, "Jack Stapleton", ns["hound_excl_victim"]["trajectory"])

    for label, d in (("Styles", styles_out), ("Hound (excl. victim)", hound_out)):
        print(f"  [{label}] N={d['n_suspects']} suspects, {d['n_chapters']} ch.:", flush=True)
        for k, v in d["summary"].items():
            if isinstance(v, dict):
                print(f"    {k:26s}: final=#{v['final_rank']} | MRR_all={v['mrr_all']:.3f} | MRR_2nd={v['mrr_second_half']:.3f} | #1_ch={v['chapters_at_rank1']}", flush=True)
            else:
                print(f"    {k:26s}: {v}", flush=True)
    return {"styles": styles_out, "hound_excl_victim": hound_out}


def main() -> None:
    out = {
        "deception_stress_test": run_deception_stress_test(n_trials=500, seed=42),
        "multiseed_cartridges": run_multiseed_cartridges(),
        "novel_baselines": run_novel_baselines(),
    }
    out_p = RESULTS_DIR / "gate3_v3_gap_closure.json"
    save_json(out_p, out)
    # Merge into paper_v2/exact_stats.json
    es_p = REPO_ROOT / "paper_v2" / "exact_stats.json"
    es = json.loads(es_p.read_text())
    es["gate3_v3_gap_closure"] = out
    es_p.write_text(json.dumps(es, indent=2) + "\n")
    print(f"\n[OK] Saved -> {out_p} and merged into {es_p}", flush=True)


if __name__ == "__main__":
    main()
