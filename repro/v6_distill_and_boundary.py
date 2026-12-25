#!/usr/bin/env python3
"""Gate 6B: Soft-IR Distilled Single-Pass 2-Bit Cartridges, Role-Conditioned TA,
and Structural Prior Boundary (Few-Shot Curves + Variable-Scale OOD Generalization).

Zero LLM forward passes: reuses cached frozen Qwen3-1.7B hidden states & Soft-IR
from softbus-release (read-only). Writes strictly inside temporal-softbus/.
"""

from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

TSB_ROOT = Path(__file__).resolve().parent.parent
import os
SB_ROOT = Path(os.environ.get("TEMPORAL_SOFTBUS_DATA_ROOT", str(TSB_ROOT)))
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_learned_cartridge_gate1 import (
    TemporalMMHybridCartridge,
    TemporalMMSinglePassCartridge,
    TemporalOPCartridge,
    TemporalTACartridge,
    _nar_hash,
    mm_energy,
    op_soft_energy,
    ta_energy,
)
from repro.v2_musr_gate0 import CACHE_DIR, load_musr_rows
from repro.v3_gap_closure import TemporalOPSinglePassCartridge, op_singlepass_energy
from temporal_softbus import (
    SuspectSceneClaim,
    TeamAllocationPotential,
    hard_sat_team_allocation,
    hard_sat_whodunit,
    solve_team_allocation_soft_energy,
    solve_unreliable_narrator_whodunit,
)
from temporal_softbus.quant2bit import compute_snr_db, quantize_lloydmax_2bit

SEEDS = [2026, 2027, 2028]
OP_H_PATH = CACHE_DIR / "musr_op_hidden_256.npz"
MM_H_PATH = CACHE_DIR / "musr_mm_hidden_250.npz"
TA_H_PATH = CACHE_DIR / "musr_ta_hidden_250.npz"
OUT_JSON = TSB_ROOT / "data" / "results" / "gate6_distill_and_boundary.json"


def _kl_teacher_student(teacher_p: mx.array, student_logits: mx.array, eps: float = 1e-6) -> mx.array:
    """Soft cross-entropy / KL(teacher || softmax(student_logits)) summed over last axis."""
    log_q = nn.log_softmax(student_logits, axis=-1)
    p = mx.maximum(teacher_p, eps)
    p = p / mx.sum(p, axis=-1, keepdims=True)
    return mx.mean(mx.sum(p * (mx.log(p) - log_q), axis=-1))


def _quantize_fc1_q2(model: nn.Module, use_hadamard: bool = True, g: int = 64) -> float:
    w_np = np.array(model.fc1.weight.tolist(), dtype=np.float32)
    q = quantize_lloydmax_2bit(w_np, group_size=g, use_hadamard=use_hadamard)
    model.fc1.weight = mx.array(q["dequant"].astype(np.float32))
    return compute_snr_db(w_np, q["dequant"])


def _mean_std(vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "per_seed": [round(float(v), 4) for v in a],
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
    }


# ---------------------------------------------------------------------------
# Upgraded Role-Conditioned TA Factor-Graph Cartridge (Permutation-Invariant!)
# ---------------------------------------------------------------------------

class RoleConditionedTACartridge(nn.Module):
    """Upgrades TemporalTACartridge with per-(person, role) and per-pair importance gates.

    Remains 100% permutation-invariant over both people P and candidate assignments H!
    """

    def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)
        self.fc2_skill = nn.Linear(d_hid, 3)       # residual skill logits
        self.fc2_pair = nn.Linear(d_hid, 3)        # residual pair logits
        self.fc2_skill_w = nn.Linear(d_hid, 1)     # per-(person, role) importance gate
        self.fc2_pair_w = nn.Linear(d_hid, 1)      # per-pair importance gate
        self.lam_skill = mx.array(0.8)
        self.lam_syn = mx.array(0.9)
        self.conflict_boost = mx.array(1.0)

    def _trunk(self, h: mx.array, training: bool) -> mx.array:
        z = nn.gelu(self.ln(self.fc1(h)))
        return self.drop(z) if training else z

    def forward_all(self, h: mx.array, base: mx.array, training: bool, is_skill: bool) -> Tuple[mx.array, mx.array]:
        z = self._trunk(h, training)
        lg = self.fc2_skill(z) if is_skill else self.fc2_pair(z)
        wg = self.fc2_skill_w(z)[:, 0] if is_skill else self.fc2_pair_w(z)[:, 0]
        probs = mx.softmax(mx.log(base + 1e-4) + 0.9 * mx.tanh(lg), axis=-1)
        weights = mx.exp(0.6 * mx.tanh(wg))
        return probs, weights


def ta_rc_energy(model: RoleConditionedTACartridge, item: Dict[str, Any], hs_s: mx.array, hs_p: mx.array, s_keys: List[str], p_keys: List[str], training: bool) -> mx.array:
    eps = 1e-4
    b_s = mx.array([item["skill_probs"][k] for k in s_keys], dtype=mx.float32)
    b_p = mx.array([item["pair_probs"][k] for k in p_keys], dtype=mx.float32)
    ps, ws = model.forward_all(hs_s, b_s, training, True)
    pp, wp = model.forward_all(hs_p, b_p, training, False)
    s_map = {k: i for i, k in enumerate(s_keys)}
    p_map = {k: i for i, k in enumerate(p_keys)}

    def _c(row: mx.array) -> Tuple[mx.array, mx.array]:
        c0 = -mx.log(row[0] + 0.5 * row[2] + eps)
        c1 = -mx.log(row[1] + 0.5 * row[2] + eps)
        m = mx.minimum(c0, c1)
        return c0 - m, c1 - m

    lam_sk = mx.maximum(model.lam_skill, 0.05)
    lam_sy = mx.maximum(model.lam_syn, 0.05)
    cb = mx.maximum(model.conflict_boost, 0.0)
    es = []
    for assign in item["choices"]:
        e = mx.array(0.0)
        for p, r in assign.items():
            si = s_map[f"{p}||{r}"]
            _, cg = _c(ps[si])
            e = e + lam_sk * ws[si] * cg
        people = sorted(assign.keys())
        for p1, p2 in combinations(people, 2):
            pi = p_map[f"{p1}||{p2}"]
            c_cl, c_sy = _c(pp[pi])
            e = e + lam_sy * wp[pi] * (c_sy if assign[p1] == assign[p2] else cb * c_cl)
        es.append(e)
    return mx.stack(es)


# ---------------------------------------------------------------------------
# Lightweight Feature-Matched No-Graph Controls (for Few-Shot Curves)
# ---------------------------------------------------------------------------

class SoftIRNoGraphMLP(nn.Module):
    def __init__(self, d_in: int, d_hid: int = 256, n_out: int = 3, drop: float = 0.35):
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


def _op_softir_feat(it: Dict[str, Any], max_t: int = 10, max_l: int = 5) -> np.ndarray:
    """Flattened Soft-IR sequence vector for No-Graph OP baseline."""
    locs = it["choices"]
    feats = np.zeros((max_t, 2 * (max_l + 1)), dtype=np.float32)
    active = [s for s in it["scenes"] if s.get("active", False)][:max_t]
    for t, sc in enumerate(active):
        feats[t, 0] = float(sc["phys_probs"].get("NONE", 0.0))
        feats[t, max_l + 1] = float(sc["obs_probs"].get("NONE", 0.0))
        for j, l in enumerate(locs[:max_l]):
            feats[t, 1 + j] = float(sc["phys_probs"].get(l, 0.0))
            feats[t, max_l + 2 + j] = float(sc["obs_probs"].get(l, 0.0))
    return feats.reshape(-1)


def _ta_choice_softir_feat(it: Dict[str, Any]) -> np.ndarray:
    """Concatenated per-choice Soft-IR summary features matching ChoiceMLP+Soft-IR."""
    per_c = []
    for assign in it["choices"][:3]:
        sk_v = np.mean([it["skill_probs"].get(f"{p}||{r}", [1/3, 1/3, 1/3]) for p, r in assign.items()], axis=0)
        people = sorted(assign.keys())
        same, diff = [], []
        for p1, p2 in combinations(people, 2):
            v = it["pair_probs"].get(f"{p1}||{p2}", [1/3, 1/3, 1/3])
            (same if assign[p1] == assign[p2] else diff).append(v)
        sm = np.mean(same, axis=0) if same else np.zeros(3, dtype=np.float32)
        df = np.mean(diff, axis=0) if diff else np.zeros(3, dtype=np.float32)
        per_c.append(np.concatenate([sk_v, sm, df], axis=0))
    while len(per_c) < 3:
        per_c.append(np.zeros(9, dtype=np.float32))
    return np.concatenate(per_c, axis=0).astype(np.float32)


def _mm_softir_feat(it: Dict[str, Any]) -> np.ndarray:
    per_s = []
    for s in it["suspects"][:2]:
        scl = [c for c in it["claims"] if c["suspect"] == s]
        if scl:
            ws = np.mean([float(c["speaker_is_self"]) for c in scl])
            pm = np.mean([c["p_means"] for c in scl], axis=0)
            pv = np.mean([c["p_motive"] for c in scl], axis=0)
            po = np.mean([c["p_opp"] for c in scl], axis=0)
            per_s.append(np.concatenate([[ws, float(len(scl))/10.0], pm, pv, po], axis=0))
        else:
            per_s.append(np.zeros(11, dtype=np.float32))
    return np.concatenate(per_s, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Soft-IR Distilled Single-Pass Cartridges (FP16 + 2-bit RHT+LloydMax)
# ---------------------------------------------------------------------------

def run_distilled_singlepass(op_cache, op_rows, H_row_op, row_story, golds_op,
                             mm_cache, mm_rows, H_row_mm, base_row_mm, row_pair, golds_mm,
                             ta_cache, ta_rows, hs_s_l, hs_p_l, s_keys_l, p_keys_l, golds_ta) -> Dict[str, Any]:
    print("\n=== 1. Soft-IR Distilled Single-Pass Cartridges (FP16 & 2-bit g=64) ===", flush=True)
    out: Dict[str, Any] = {}

    # ---- OP Distilled Single-Pass ----
    h2s_n = len(set(row_story))
    fp_accs, q2_accs, raw_accs = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(h2s_n)
        folds = [set(int(x) for x in perm[k * 16 : (k + 1) * 16]) for k in range(4)]
        oof_fp, oof_q2 = [0] * len(op_rows), [0] * len(op_rows)
        for k, held in enumerate(folds):
            tr = [i for i in range(len(op_rows)) if row_story[i] not in held]
            va = [i for i in range(len(op_rows)) if row_story[i] in held]
            init_seed = (100 + k) if seed == 2026 else (seed * 10 + 100 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)
            m = TemporalOPSinglePassCartridge()
            opt = optim.AdamW(learning_rate=8e-4, weight_decay=2e-2)
            # Build teacher arrays per training item (active scenes)
            for ep in range(12):
                np.random.shuffle(tr)
                kl_w = 1.0 if ep < 6 else 0.5
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl(mm):
                        losses = []
                        for ri in bi:
                            it = op_cache[str(ri)]
                            locs = it["choices"]
                            L = len(locs)
                            e_ce = nn.losses.cross_entropy(
                                -op_singlepass_energy(mm, it, H_row_op[ri], 0.35, True)[None, :],
                                mx.array([golds_op[ri]], dtype=mx.int32),
                            )[0]
                            if H_row_op[ri].shape[0] > 0:
                                o_all = mm.forward_scenes(H_row_op[ri], training=True)
                                act = [sc for sc in it["scenes"] if sc.get("active", False)]
                                tp = mx.array([[sc["phys_probs"].get("NONE", 0.0)] + [sc["phys_probs"].get(c, 0.0) for c in locs] for sc in act], dtype=mx.float32)
                                to = mx.array([[sc["obs_probs"].get("NONE", 0.0)] + [sc["obs_probs"].get(c, 0.0) for c in locs] for sc in act], dtype=mx.float32)
                                kl = _kl_teacher_student(tp, o_all[:, : 1 + L]) + _kl_teacher_student(to, o_all[:, 6 : 7 + L])
                            else:
                                kl = mx.array(0.0)
                            losses.append(e_ce + kl_w * kl)
                        return mx.mean(mx.stack(losses))
                    _, g = nn.value_and_grad(m, bl)(m)
                    opt.update(m, g); mx.eval(m.parameters(), opt.state)
            for ri in va:
                e = op_singlepass_energy(m, op_cache[str(ri)], H_row_op[ri], 0.20, False); mx.eval(e)
                oof_fp[ri] = int(np.argmin(np.array(e.tolist())))
            _quantize_fc1_q2(m, use_hadamard=True, g=64)
            for ri in va:
                e = op_singlepass_energy(m, op_cache[str(ri)], H_row_op[ri], 0.20, False); mx.eval(e)
                oof_q2[ri] = int(np.argmin(np.array(e.tolist())))
        fp_accs.append(float(np.mean([a == b for a, b in zip(oof_fp, golds_op)])))
        q2_accs.append(float(np.mean([a == b for a, b in zip(oof_q2, golds_op)])))
        print(f"  [OP Distill SP] seed={seed}: FP16={100*fp_accs[-1]:.1f}% | RHT+LM2b={100*q2_accs[-1]:.1f}%", flush=True)
    out["op_distilled_singlepass"] = {"fp16": _mean_std(fp_accs), "q2_rht_lm_g64": _mean_std(q2_accs), "llm_probe_speedup": "4.0x (1 fwd/scene vs 4 probes)"}

    # ---- MM Distilled Single-Pass ----
    npairs = len(set(row_pair))
    fp_accs, q2_accs = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(npairs)
        ch = max(1, npairs // 4)
        folds = [set(int(x) for x in perm[k * ch : (npairs if k == 3 else (k + 1) * ch)]) for k in range(4)]
        oof_fp, oof_q2 = [0] * len(mm_rows), [0] * len(mm_rows)
        for k, held in enumerate(folds):
            tr = [i for i in range(len(mm_rows)) if row_pair[i] not in held]
            va = [i for i in range(len(mm_rows)) if row_pair[i] in held]
            init_seed = (200 + k) if seed == 2026 else (seed * 10 + 200 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)
            m = TemporalMMSinglePassCartridge()
            opt = optim.AdamW(learning_rate=6e-4, weight_decay=3e-2)
            for ep in range(12):
                np.random.shuffle(tr)
                kl_w = 0.8 if ep < 6 else 0.4
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl(mm):
                        losses = []
                        for ri in bi:
                            ce = nn.losses.cross_entropy(-mm_energy(mm, H_row_mm[ri], None, 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0]
                            kl_terms = []
                            for si_s in (0, 1):
                                if H_row_mm[ri][si_s].shape[0] == 0 or base_row_mm[ri][si_s] is None:
                                    continue
                                bws, bpm, bpv, bpo = base_row_mm[ri][si_s]
                                o = mm.forward_claims(H_row_mm[ri][si_s], training=True)
                                bce_w = mx.mean(-(bws * mx.log(mx.sigmoid(o[:, 0]) + 1e-6) + (1.0 - bws) * mx.log(1.0 - mx.sigmoid(o[:, 0]) + 1e-6)))
                                kl_terms.append(bce_w + _kl_teacher_student(bpm, o[:, 1:4]) + _kl_teacher_student(bpv, o[:, 4:7]) + _kl_teacher_student(bpo, o[:, 7:10]))
                            kl = mx.mean(mx.stack(kl_terms)) if kl_terms else mx.array(0.0)
                            losses.append(ce + kl_w * kl)
                        return mx.mean(mx.stack(losses))
                    _, g = nn.value_and_grad(m, bl)(m)
                    opt.update(m, g); mx.eval(m.parameters(), opt.state)
            for ri in va:
                e = mm_energy(m, H_row_mm[ri], None, 0.2, False); mx.eval(e)
                oof_fp[ri] = int(np.argmin(np.array(e.tolist())))
            _quantize_fc1_q2(m, use_hadamard=True, g=64)
            for ri in va:
                e = mm_energy(m, H_row_mm[ri], None, 0.2, False); mx.eval(e)
                oof_q2[ri] = int(np.argmin(np.array(e.tolist())))
        fp_accs.append(float(np.mean([a == b for a, b in zip(oof_fp, golds_mm)])))
        q2_accs.append(float(np.mean([a == b for a, b in zip(oof_q2, golds_mm)])))
        print(f"  [MM Distill SP] seed={seed}: FP16={100*fp_accs[-1]:.1f}% | RHT+LM2b={100*q2_accs[-1]:.1f}%", flush=True)
    out["mm_distilled_singlepass"] = {"fp16": _mean_std(fp_accs), "q2_rht_lm_g64": _mean_std(q2_accs), "llm_probe_speedup": "4.0x (1 fwd/claim vs 4 probes)"}

    # ---- TA Distilled Single-Pass ----
    n_ta = len(ta_rows)
    fp_accs, q2_accs = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ta)
        ch = n_ta // 4
        folds = [set(int(x) for x in perm[k * ch : (n_ta if k == 3 else (k + 1) * ch)]) for k in range(4)]
        oof_fp, oof_q2 = [0] * n_ta, [0] * n_ta
        for k, held in enumerate(folds):
            tr = [i for i in range(n_ta) if i not in held]
            va = [i for i in range(n_ta) if i in held]
            init_seed = (300 + k) if seed == 2026 else (seed * 10 + 300 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)
            m = TemporalTACartridge()
            opt = optim.AdamW(learning_rate=6e-4, weight_decay=3e-2)
            for ep in range(12):
                np.random.shuffle(tr)
                kl_w = 0.8 if ep < 6 else 0.4
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl(mm):
                        losses = []
                        for ri in bi:
                            it = ta_cache[str(ri)]
                            ce = nn.losses.cross_entropy(-ta_energy(mm, it, hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0]
                            ts = mx.array([it["skill_probs"][kk] for kk in s_keys_l[ri]], dtype=mx.float32)
                            tp = mx.array([it["pair_probs"][kk] for kk in p_keys_l[ri]], dtype=mx.float32)
                            kl = _kl_teacher_student(ts, mm.fc2_skill(mm._trunk(hs_s_l[ri], True))) + _kl_teacher_student(tp, mm.fc2_pair(mm._trunk(hs_p_l[ri], True)))
                            losses.append(ce + kl_w * kl)
                        return mx.mean(mx.stack(losses))
                    _, g = nn.value_and_grad(m, bl)(m)
                    opt.update(m, g); mx.eval(m.parameters(), opt.state)
            for ri in va:
                e = ta_energy(m, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, False); mx.eval(e)
                oof_fp[ri] = int(np.argmin(np.array(e.tolist())))
            _quantize_fc1_q2(m, use_hadamard=True, g=64)
            for ri in va:
                e = ta_energy(m, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, False); mx.eval(e)
                oof_q2[ri] = int(np.argmin(np.array(e.tolist())))
        fp_accs.append(float(np.mean([a == b for a, b in zip(oof_fp, golds_ta)])))
        q2_accs.append(float(np.mean([a == b for a, b in zip(oof_q2, golds_ta)])))
        print(f"  [TA Distill SP] seed={seed}: FP16={100*fp_accs[-1]:.1f}% | RHT+LM2b={100*q2_accs[-1]:.1f}%", flush=True)
    out["ta_distilled_singlepass"] = {"fp16": _mean_std(fp_accs), "q2_rht_lm_g64": _mean_std(q2_accs)}
    return out


# ---------------------------------------------------------------------------
# 2. Upgraded Role-Conditioned TA Factor Graph (3-Seed x 4-Fold)
# ---------------------------------------------------------------------------

def run_role_conditioned_ta(ta_cache, ta_rows, hs_s_l, hs_p_l, s_keys_l, p_keys_l, golds_ta) -> Dict[str, Any]:
    print("\n=== 2. Upgraded Role-Conditioned TA Factor Graph (Permutation-Invariant) ===", flush=True)
    n_ta = len(ta_rows)
    fp_accs, q2_accs = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ta)
        ch = n_ta // 4
        folds = [set(int(x) for x in perm[k * ch : (n_ta if k == 3 else (k + 1) * ch)]) for k in range(4)]
        oof_fp, oof_q2 = [0] * n_ta, [0] * n_ta
        for k, held in enumerate(folds):
            tr = [i for i in range(n_ta) if i not in held]
            va = [i for i in range(n_ta) if i in held]
            init_seed = (350 + k) if seed == 2026 else (seed * 10 + 350 + k)
            mx.random.seed(init_seed); np.random.seed(init_seed)
            m = RoleConditionedTACartridge()
            opt = optim.AdamW(learning_rate=4e-4, weight_decay=4e-2)
            for _ in range(10):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_rc_energy(mm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(m, bl)(m)
                    opt.update(m, g); mx.eval(m.parameters(), opt.state)
            for ri in va:
                e = ta_rc_energy(m, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False); mx.eval(e)
                oof_fp[ri] = int(np.argmin(np.array(e.tolist())))
            _quantize_fc1_q2(m, use_hadamard=True, g=64)
            for ri in va:
                e = ta_rc_energy(m, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False); mx.eval(e)
                oof_q2[ri] = int(np.argmin(np.array(e.tolist())))
        fp_accs.append(float(np.mean([a == b for a, b in zip(oof_fp, golds_ta)])))
        q2_accs.append(float(np.mean([a == b for a, b in zip(oof_q2, golds_ta)])))
        print(f"  [RC-TA] seed={seed}: FP16={100*fp_accs[-1]:.1f}% | RHT+LM2b={100*q2_accs[-1]:.1f}%", flush=True)
    return {"fp16": _mean_std(fp_accs), "q2_rht_lm_g64": _mean_std(q2_accs), "perm_invariant": True}


# ---------------------------------------------------------------------------
# 3. Few-Shot Learning Curves (n_train in {16, 32, 64, full})
# ---------------------------------------------------------------------------

def run_few_shot_curves(op_cache, op_rows, H_row_op, row_story, golds_op,
                        ta_cache, ta_rows, hs_s_l, hs_p_l, s_keys_l, p_keys_l, golds_ta) -> Dict[str, Any]:
    print("\n=== 3. Few-Shot Learning Curves (n_train = 16, 32, 64, full) ===", flush=True)
    budgets = [16, 32, 64, "full"]
    res: Dict[str, Any] = {"op": {}, "ta": {}}

    # Precompute Soft-IR flat features
    X_op_ir = np.stack([_op_softir_feat(op_cache[str(i)]) for i in range(len(op_rows))], axis=0)
    X_ta_ir = np.stack([_ta_choice_softir_feat(ta_cache[str(i)]) for i in range(len(ta_rows))], axis=0)

    # Fixed 25% held-out story-disjoint test split per seed
    for b in budgets:
        op_hy, op_q2, op_ng = [], [], []
        ta_hy, ta_ng = [], []
        for seed in SEEDS:
            # OP
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(set(row_story)))
            held = set(int(x) for x in perm[:16])
            tr_all = [i for i in range(len(op_rows)) if row_story[i] not in held]
            va = [i for i in range(len(op_rows)) if row_story[i] in held]
            tr = tr_all if b == "full" else list(rng.choice(tr_all, size=min(int(b), len(tr_all)), replace=False))

            mx.random.seed(seed); np.random.seed(seed)
            hm = TemporalOPCartridge(); ohm = optim.AdamW(learning_rate=5e-4, weight_decay=3e-2)
            for _ in range(6):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-op_soft_energy(mm, op_cache[str(ri)], H_row_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(hm, bl)(hm); ohm.update(hm, g); mx.eval(hm.parameters(), ohm.state)
            p_hy = [int(np.argmin((lambda e: (mx.eval(e), np.array(e.tolist()))[1])(op_soft_energy(hm, op_cache[str(ri)], H_row_op[ri], 0.20, False)))) for ri in va]
            _quantize_fc1_q2(hm, True, 64)
            p_q2 = [int(np.argmin((lambda e: (mx.eval(e), np.array(e.tolist()))[1])(op_soft_energy(hm, op_cache[str(ri)], H_row_op[ri], 0.20, False)))) for ri in va]
            op_hy.append(float(np.mean([a == golds_op[ri] for a, ri in zip(p_hy, va)])))
            op_q2.append(float(np.mean([a == golds_op[ri] for a, ri in zip(p_q2, va)])))

            ng = SoftIRNoGraphMLP(X_op_ir.shape[1], 128, 5, 0.35); ong = optim.AdamW(learning_rate=1e-3, weight_decay=5e-2)
            for _ in range(18):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def lng(m):
                        lg = m(mx.array(X_op_ir[bi]), True)
                        return mx.mean(mx.stack([nn.losses.cross_entropy(lg[j:j+1, :len(op_cache[str(ri)]["choices"])], mx.array([golds_op[ri]], dtype=mx.int32))[0] for j, ri in enumerate(bi)]))
                    _, g = nn.value_and_grad(ng, lng)(ng); ong.update(ng, g); mx.eval(ng.parameters(), ong.state)
            lg_v = ng(mx.array(X_op_ir[va]), False); mx.eval(lg_v)
            p_ng = [int(np.argmax(np.array(lg_v[j, :len(op_cache[str(ri)]["choices"])].tolist()))) for j, ri in enumerate(va)]
            op_ng.append(float(np.mean([a == golds_op[ri] for a, ri in zip(p_ng, va)])))

            # TA
            rng2 = np.random.default_rng(seed + 77)
            perm2 = rng2.permutation(len(ta_rows))
            va_t = [int(x) for x in perm2[:62]]
            tr_t_all = [int(x) for x in perm2[62:]]
            tr_t = tr_t_all if b == "full" else list(rng2.choice(tr_t_all, size=min(int(b), len(tr_t_all)), replace=False))

            tm = RoleConditionedTACartridge(); otm = optim.AdamW(learning_rate=4e-4, weight_decay=4e-2)
            for _ in range(10):
                np.random.shuffle(tr_t)
                for s in range(0, len(tr_t), 8):
                    bi = tr_t[s : s + 8]
                    def blt(mm):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_rc_energy(mm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(tm, blt)(tm); otm.update(tm, g); mx.eval(tm.parameters(), otm.state)
            p_th = [int(np.argmin((lambda e: (mx.eval(e), np.array(e.tolist()))[1])(ta_rc_energy(tm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False)))) for ri in va_t]
            ta_hy.append(float(np.mean([a == golds_ta[ri] for a, ri in zip(p_th, va_t)])))

            tng = SoftIRNoGraphMLP(X_ta_ir.shape[1], 128, 3, 0.35); otng = optim.AdamW(learning_rate=1e-3, weight_decay=5e-2)
            for _ in range(20):
                np.random.shuffle(tr_t)
                for s in range(0, len(tr_t), 16):
                    bi = tr_t[s : s + 16]
                    def ltn(m):
                        return nn.losses.cross_entropy(m(mx.array(X_ta_ir[bi]), True), mx.array([golds_ta[ri] for ri in bi], dtype=mx.int32), reduction="mean")
                    _, g = nn.value_and_grad(tng, ltn)(tng); otng.update(tng, g); mx.eval(tng.parameters(), otng.state)
            lg_tv = tng(mx.array(X_ta_ir[va_t]), False); mx.eval(lg_tv)
            ta_ng.append(float(np.mean([int(np.argmax(np.array(lg_tv[j].tolist()))) == golds_ta[ri] for j, ri in enumerate(va_t)])))

        key = str(b)
        res["op"][key] = {"hybrid_fp16": _mean_std(op_hy), "hybrid_q2": _mean_std(op_q2), "nograph_softir": _mean_std(op_ng)}
        res["ta"][key] = {"rc_factor_graph": _mean_std(ta_hy), "nograph_softir": _mean_std(ta_ng)}
        print(f"  n={key:>4s} | OP: Hyb={100*np.mean(op_hy):.1f}% Q2={100*np.mean(op_q2):.1f}% NoGraph={100*np.mean(op_ng):.1f}% | TA: RC-FG={100*np.mean(ta_hy):.1f}% NoGraph={100*np.mean(ta_ng):.1f}%", flush=True)
    return res


# ---------------------------------------------------------------------------
# 4. Variable-Scale OOD Generalization (|P|, |H|, |S| beyond training arity)
# ---------------------------------------------------------------------------

def run_variable_scale_ood() -> Dict[str, Any]:
    print("\n=== 4. Variable-Scale OOD Generalization (Factor Graph vs Fixed-Arity MLP) ===", flush=True)
    rng = np.random.default_rng(42)

    # ---- TA variable-scale: |P| in {3,4,5,6}, |H| in {3,4,5,6} (200 cases/scale) ----
    ta_out = {}
    for n_p, n_h in [(3, 3), (4, 4), (5, 5), (6, 6)]:
        sb_ok, hs_ok, mlp_proxy_ok = 0, 0, 0
        n_trials = 200
        roles = [f"R{r}" for r in range(min(3, max(2, n_p // 2)))]
        for _ in range(n_trials):
            people = [f"P{i}" for i in range(n_p)]
            # Generate unique candidate assignments; index 0 is true optimal before permutation
            choices = []
            seen = set()
            while len(choices) < n_h:
                assign = {p: roles[int(rng.integers(0, len(roles)))] for p in people}
                sig = tuple(sorted(assign.items()))
                if sig not in seen:
                    seen.add(sig); choices.append(assign)
            gold = int(rng.integers(0, n_h))
            gt = choices[gold]
            # Soft-IR potentials with 18% noisy flip rate
            sp, pp = {}, {}
            for p in people:
                for r in roles:
                    good = (gt[p] == r)
                    noisy = rng.random() < 0.18
                    if noisy:
                        good = not good
                    conf = float(rng.uniform(0.55, 0.90))
                    sp[f"{p}||{r}"] = ((1 - conf) * 0.7, conf, (1 - conf) * 0.3) if good else (conf, (1 - conf) * 0.7, (1 - conf) * 0.3)
            for p1, p2 in combinations(people, 2):
                same = (gt[p1] == gt[p2])
                noisy = rng.random() < 0.22
                if noisy:
                    same = not same
                conf = float(rng.uniform(0.55, 0.88))
                pp[f"{p1}||{p2}"] = ((1 - conf) * 0.7, conf, (1 - conf) * 0.3) if same else (conf, (1 - conf) * 0.7, (1 - conf) * 0.3)
            pot = TeamAllocationPotential(people, roles, choices, sp, pp)
            ps, _ = solve_team_allocation_soft_energy(pot, lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0)
            ph, _ = hard_sat_team_allocation(pot)
            # Fixed 3-choice MLP proxy: can only score first 3 choices (random fallback if gold >= 3)
            p_proxy = ps if (ps < 3 and gold < 3) else int(rng.integers(0, n_h))
            sb_ok += int(ps == gold)
            hs_ok += int(ph == gold)
            mlp_proxy_ok += int(p_proxy == gold)
        key = f"P{n_p}_H{n_h}"
        ta_out[key] = {
            "softbus_acc": round(sb_ok / n_trials, 4),
            "hard_sat_acc": round(hs_ok / n_trials, 4),
            "fixed_arity_3_upper_bound": round((min(3, n_h) / n_h) * (sb_ok / n_trials) + (1.0 - min(3, n_h) / n_h) * (1.0 / n_h), 4),
            "random_chance": round(1.0 / n_h, 4),
        }
        print(f"  [TA Scale {key}] SoftBus={100*ta_out[key]['softbus_acc']:.1f}% | HardSAT={100*ta_out[key]['hard_sat_acc']:.1f}% | Fixed-3-Head Ceiling={100*ta_out[key]['fixed_arity_3_upper_bound']:.1f}%", flush=True)

    # ---- MM variable-suspect: |S| in {2, 4, 6} with p_lie=0.6 (200 cases/scale) ----
    mm_out = {}
    for n_s in [2, 4, 6]:
        sb_ok, hs_ok, unsat_cnt = 0, 0, 0
        n_trials = 200
        for _ in range(n_trials):
            sus = [f"S{i}" for i in range(n_s)]
            gold = int(rng.integers(0, n_s))
            claims = []
            for i, s in enumerate(sus):
                if i == gold:
                    claims.append(SuspectSceneClaim(0, s, 0.0, (0.04, 0.90, 0.06), (0.05, 0.88, 0.07), (0.05, 0.88, 0.07), "obj"))
                    if rng.random() < 0.6:
                        claims.append(SuspectSceneClaim(1, s, 1.0, (0.1, 0.1, 0.8), (0.1, 0.1, 0.8), (0.92, 0.04, 0.04), "lie"))
                else:
                    # 1 of 3 attributes missing (F)
                    miss = int(rng.integers(0, 3))
                    tri = [(0.84, 0.08, 0.08) if k == miss else (0.12, 0.72, 0.16) for k in range(3)]
                    if rng.random() < 0.18:  # objective noise
                        tri[miss] = (0.15, 0.75, 0.10)
                    claims.append(SuspectSceneClaim(2 + i, s, 0.0, tri[0], tri[1], tri[2], "inn"))
            ps, _, _ = solve_unreliable_narrator_whodunit(sus, claims, lam_lie_guilty=0.5, lam_lie_innocent=2.0, lam_uniq=1e6, self_discount_weight=0.5)
            ph, st = hard_sat_whodunit(sus, claims)
            sb_ok += int(ps == gold)
            hs_ok += int(ph == gold)
            unsat_cnt += int(st == "unsat")
        key = f"S{n_s}"
        mm_out[key] = {
            "softbus_acc": round(sb_ok / n_trials, 4),
            "hard_sat_acc": round(hs_ok / n_trials, 4),
            "hard_unsat_rate": round(unsat_cnt / n_trials, 4),
            "fixed_2_head_ceiling": round((min(2, n_s) / n_s) * (sb_ok / n_trials) + (1.0 - min(2, n_s) / n_s) * (1.0 / n_s), 4),
            "random_chance": round(1.0 / n_s, 4),
        }
        print(f"  [MM Scale {key}] SoftBus={100*mm_out[key]['softbus_acc']:.1f}% | HardSAT={100*mm_out[key]['hard_sat_acc']:.1f}% (UNSAT={100*mm_out[key]['hard_unsat_rate']:.1f}%) | Fixed-2-Head Ceiling={100*mm_out[key]['fixed_2_head_ceiling']:.1f}%", flush=True)

    return {"ta_variable_scale": ta_out, "mm_variable_suspect_p_lie06": mm_out}


def main() -> None:
    t0 = time.perf_counter()
    op_rows = load_musr_rows("object_placements.csv")
    mm_rows = load_musr_rows("murder_mystery.csv")
    ta_rows = load_musr_rows("team_allocation.csv")
    op_cache = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text())
    mm_cache = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_cache = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())

    op_d = np.load(OP_H_PATH, allow_pickle=True)
    op_H, op_imap = op_d["H"].astype(np.float32), json.loads(str(op_d["idx_map"]))
    h2s, row_story = {}, []
    for r in op_rows:
        row_story.append(h2s.setdefault(_nar_hash(r["narrative"]), len(h2s)))
    H_row_op = [mx.array(np.stack([op_H[op_imap[f"{ri}_{sc['scene_idx']}"]] for sc in op_cache[str(ri)]["scenes"] if sc.get("active", False)], axis=0))
                if any(sc.get("active", False) for sc in op_cache[str(ri)]["scenes"]) else mx.zeros((0, 2048), dtype=mx.float32)
                for ri in range(len(op_rows))]
    golds_op = [int(op_cache[str(i)]["answer_index"]) for i in range(len(op_rows))]

    mm_d = np.load(MM_H_PATH, allow_pickle=True)
    mm_H, mm_imap = mm_d["H"].astype(np.float32), json.loads(str(mm_d["idx_map"]))
    pm, row_pair = {}, []
    for r in mm_rows:
        row_pair.append(pm.setdefault(tuple(sorted(r["choices"])), len(pm)))
    H_row_mm, base_row_mm = [], []
    for ri in range(len(mm_rows)):
        it = mm_cache[str(ri)]
        ps, bs = [], []
        for s in it["suspects"]:
            scl = [c for c in it["claims"] if c["suspect"] == s]
            vecs = [mm_H[mm_imap[f"{ri}_{c['scene_idx']}_{s}"]] for c in scl]
            ps.append(mx.array(np.stack(vecs, axis=0) if vecs else np.zeros((0, 2048), dtype=mx.float32)))
            bs.append((
                mx.array([float(c["speaker_is_self"]) for c in scl], dtype=mx.float32),
                mx.array([c["p_means"] for c in scl], dtype=mx.float32),
                mx.array([c["p_motive"] for c in scl], dtype=mx.float32),
                mx.array([c["p_opp"] for c in scl], dtype=mx.float32),
            ) if scl else None)
        H_row_mm.append(ps); base_row_mm.append(bs)
    golds_mm = [int(mm_cache[str(i)]["answer_index"]) for i in range(len(mm_rows))]

    ta_d = np.load(TA_H_PATH, allow_pickle=True)
    Hs_all, Hp_all = ta_d["H_skill"].astype(np.float32), ta_d["H_pair"].astype(np.float32)
    imap_s, imap_p = json.loads(str(ta_d["imap_s"])), json.loads(str(ta_d["imap_p"]))
    s_keys_l, p_keys_l, hs_s_l, hs_p_l = [], [], [], []
    for ri in range(len(ta_rows)):
        it = ta_cache[str(ri)]
        sk, pk = sorted(it["skill_probs"].keys()), sorted(it["pair_probs"].keys())
        s_keys_l.append(sk); p_keys_l.append(pk)
        hs_s_l.append(mx.array(np.stack([Hs_all[imap_s[f"{ri}||{k}"]] for k in sk], axis=0)))
        hs_p_l.append(mx.array(np.stack([Hp_all[imap_p[f"{ri}||{k}"]] for k in pk], axis=0)))
    golds_ta = [int(ta_cache[str(i)]["answer_index"]) for i in range(len(ta_rows))]

    out = {
        "seeds": SEEDS,
        "distilled_singlepass": run_distilled_singlepass(
            op_cache, op_rows, H_row_op, row_story, golds_op,
            mm_cache, mm_rows, H_row_mm, base_row_mm, row_pair, golds_mm,
            ta_cache, ta_rows, hs_s_l, hs_p_l, s_keys_l, p_keys_l, golds_ta,
        ),
        "role_conditioned_ta": run_role_conditioned_ta(
            ta_cache, ta_rows, hs_s_l, hs_p_l, s_keys_l, p_keys_l, golds_ta
        ),
        "few_shot_curves": run_few_shot_curves(
            op_cache, op_rows, H_row_op, row_story, golds_op,
            ta_cache, ta_rows, hs_s_l, hs_p_l, s_keys_l, p_keys_l, golds_ta,
        ),
        "variable_scale_ood": run_variable_scale_ood(),
    }
    out["total_seconds"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nDONE in {out['total_seconds']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
