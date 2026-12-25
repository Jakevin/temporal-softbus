#!/usr/bin/env python3
"""Gate 1 Exp 2b: End-to-End Differentiable ~1.1 MB FP16 Temporal Cartridges + No-Graph MLP Controls.

4-Fold Story-Disjoint Cross-Validation across ALL 3 TAUR-Lab/MuSR splits (756 stories):
  - OP (256 rows, 64 story clusters)   : Zero-Shot SoftBus vs No-Graph MLP vs Hybrid Residual Cartridge
  - MM (250 rows, ~115 pair clusters)  : Zero-Shot SoftBus vs No-Graph MLP vs Single-Pass & Hybrid Residual Cartridges
  - TA (250 rows, 250 story clusters)  : Zero-Shot SoftBus vs No-Graph MLP vs Single-Pass Role-Synergy Cartridge

Exports FP16 .safetensors cartridges to results/v2/cartridges/ and computes story/pair-clustered
95% CIs + paired cluster-bootstrap p-values (R=10,000, seed=42).
"""

from __future__ import annotations

import gc
import hashlib
import json
import re
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load as lm_load

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repro.v2_musr_gate0 import (
    CACHE_DIR,
    QWEN17B,
    RESULTS_DIR,
    bootstrap_ci,
    chunk_mm_scenes,
    format_chat_prompt,
    load_musr_rows,
    object_mentioned_in_scene,
    parse_op_question,
    save_json,
    split_paragraphs,
)
from repro.v2_musr_gate1 import cluster_bootstrap_acc_and_paired_p
from repro.v2_musr_team_gate1 import parse_ta_choice
from temporal_softbus import (
    SceneBeliefPotential,
    SuspectSceneClaim,
    TeamAllocationPotential,
    solve_team_allocation_soft_energy,
    solve_temporal_epistemic_belief,
    solve_unreliable_narrator_whodunit,
)

CART_OUT_DIR = RESULTS_DIR / "cartridges"
OP_H_PATH = CACHE_DIR / "musr_op_hidden_256.npz"
MM_H_PATH = CACHE_DIR / "musr_mm_hidden_250.npz"
TA_H_PATH = CACHE_DIR / "musr_ta_hidden_250.npz"


def _nar_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _last_hidden(model: Any, ids: List[int]) -> np.ndarray:
    x = mx.array([ids], dtype=mx.int32)
    h = model.model(x)[0, -1, :].astype(mx.float32)
    h = h / (mx.sqrt(mx.sum(h * h)) + 1e-8)
    mx.eval(h)
    return np.array(h.tolist(), dtype=np.float16)


def _save_fp16(model: nn.Module, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.set_dtype(mx.float16)
    model.save_weights(str(path))
    return float(path.stat().st_size / (1024.0 * 1024.0))


def softmin_vec(x: mx.array, tau: float = 0.35, axis: int = -1) -> mx.array:
    return -tau * mx.logsumexp(-x / tau, axis=axis)


def extract_all_hidden_states(op_rows, mm_rows, ta_rows):
    need_op = not OP_H_PATH.exists()
    need_mm = not MM_H_PATH.exists()
    need_ta = not TA_H_PATH.exists()
    if need_op or need_mm or need_ta:
        print(f"=== Loading Qwen3-1.7B for single-pass hidden states (OP={need_op}, MM={need_mm}, TA={need_ta}) ===", flush=True)
        model, tok = lm_load(QWEN17B)

        if need_op:
            sys_op = "Summarize object placement and agent observation state in this scene."
            hs, imap = [], {}
            t0 = time.perf_counter()
            for ri, row in enumerate(op_rows):
                agent, obj = parse_op_question(row["question"])
                locs = ", ".join(row["choices"])
                for si, para in enumerate(split_paragraphs(row["narrative"])):
                    if not object_mentioned_in_scene(obj, para):
                        continue
                    u = f"Scene:\n{para}\n\nTrack object='{obj}', agent='{agent}', locations=[{locs}]."
                    ids = tok.encode(format_chat_prompt(tok, u, sys_op), add_special_tokens=False)
                    imap[f"{ri}_{si}"] = len(hs)
                    hs.append(_last_hidden(model, ids))
                if (ri + 1) % 64 == 0 or ri + 1 == len(op_rows):
                    print(f"  [OP h] {ri+1}/{len(op_rows)} ({len(hs)} scenes, {time.perf_counter()-t0:.1f}s)", flush=True)
            np.savez(OP_H_PATH, H=np.stack(hs, axis=0), idx_map=json.dumps(imap))

        if need_mm:
            sys_mm = "Summarize detective evidence (self-testimony, means, motive, opportunity) for this suspect."
            hs, imap = [], {}
            t0 = time.perf_counter()
            for ri, row in enumerate(mm_rows):
                for si, sc in enumerate(chunk_mm_scenes(row["narrative"], target_words=130)):
                    for sus in row["choices"]:
                        if not re.search(rf"\b{re.escape(sus)}\b", sc, flags=re.I):
                            continue
                        u = f"Passage:\n{sc}\n\nAssess suspect='{sus}' on self-report vs objective, means, motive, and opportunity."
                        ids = tok.encode(format_chat_prompt(tok, u, sys_mm), add_special_tokens=False)
                        imap[f"{ri}_{si}_{sus}"] = len(hs)
                        hs.append(_last_hidden(model, ids))
                if (ri + 1) % 50 == 0 or ri + 1 == len(mm_rows):
                    print(f"  [MM h] {ri+1}/{len(mm_rows)} ({len(hs)} claims, {time.perf_counter()-t0:.1f}s)", flush=True)
            np.savez(MM_H_PATH, H=np.stack(hs, axis=0), idx_map=json.dumps(imap))

        if need_ta:
            sys_ta = "Summarize each person's task skills and teammate chemistry for team allocation."
            hs_s, hs_p, imap_s, imap_p = [], [], {}, {}
            t0 = time.perf_counter()
            for ri, row in enumerate(ta_rows):
                pcs = [parse_ta_choice(c) for c in row["choices"]]
                people = sorted(pcs[0].keys())
                roles = sorted(set(pcs[0].values()))
                st = row["narrative"]
                for p in people:
                    for r in roles:
                        u = f"Story:\n{st}\n\nSuitability of {p} for task '{r}'."
                        ids = tok.encode(format_chat_prompt(tok, u, sys_ta), add_special_tokens=False)
                        imap_s[f"{ri}||{p}||{r}"] = len(hs_s)
                        hs_s.append(_last_hidden(model, ids))
                for p1, p2 in combinations(people, 2):
                    u = f"Story:\n{st}\n\nTeamwork compatibility between {p1} and {p2}."
                    ids = tok.encode(format_chat_prompt(tok, u, sys_ta), add_special_tokens=False)
                    imap_p[f"{ri}||{p1}||{p2}"] = len(hs_p)
                    hs_p.append(_last_hidden(model, ids))
                if (ri + 1) % 50 == 0 or ri + 1 == len(ta_rows):
                    print(f"  [TA h] {ri+1}/{len(ta_rows)} (skills={len(hs_s)}, pairs={len(hs_p)}, {time.perf_counter()-t0:.1f}s)", flush=True)
            np.savez(
                TA_H_PATH,
                H_skill=np.stack(hs_s, axis=0),
                H_pair=np.stack(hs_p, axis=0),
                imap_s=json.dumps(imap_s),
                imap_p=json.dumps(imap_p),
            )

        del model, tok
        mx.clear_cache()
        gc.collect()

    op_d = np.load(OP_H_PATH, allow_pickle=True)
    mm_d = np.load(MM_H_PATH, allow_pickle=True)
    ta_d = np.load(TA_H_PATH, allow_pickle=True)
    return (
        {"H": op_d["H"].astype(np.float32), "idx_map": json.loads(str(op_d["idx_map"]))},
        {"H": mm_d["H"].astype(np.float32), "idx_map": json.loads(str(mm_d["idx_map"]))},
        {
            "H_skill": ta_d["H_skill"].astype(np.float32),
            "H_pair": ta_d["H_pair"].astype(np.float32),
            "imap_s": json.loads(str(ta_d["imap_s"])),
            "imap_p": json.loads(str(ta_d["imap_p"])),
        },
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class NoGraphPoolMLP(nn.Module):
    """Parameter-matched control (~1.05 MB FP16): predicts choice logits WITHOUT any factor graph."""
    def __init__(self, d_in: int = 2048, d_hid: int = 256, n_out: int = 5, drop: float = 0.35):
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


class TemporalOPCartridge(nn.Module):
    """Hybrid Residual Temporal DP Cartridge (~1.05 MB FP16)."""
    def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.30):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(d_hid, 4)
        self.lam_move = mx.array(0.2)
        self.lam_obs = mx.array(0.2)
        self.lam_phys = mx.array(2.8)
        self.lam_init = mx.array(0.6)

    def gates(self, h: mx.array, training: bool = False) -> mx.array:
        z = nn.gelu(self.ln(self.fc1(h)))
        if training:
            z = self.drop(z)
        return self.fc2(z)


def op_soft_energy(model: TemporalOPCartridge, item: Dict[str, Any], H_item: mx.array, tau: float = 0.35, training: bool = False) -> mx.array:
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
    g_all = model.gates(H_item, training=training) if H_item.shape[0] > 0 else None
    g_ptr = 0
    for t, sc in enumerate(scenes):
        pp_loc = mx.array([max(float(sc["phys_probs"].get(c, 0.0)), 0.0) for c in locs], dtype=mx.float32)
        pp_none = mx.array(max(float(sc["phys_probs"].get("NONE", 0.0)), 0.0), dtype=mx.float32)
        op_loc = mx.array([max(float(sc["obs_probs"].get(c, 0.0)), 0.0) for c in locs], dtype=mx.float32)
        op_none = mx.array(max(float(sc["obs_probs"].get("NONE", 0.0)), 0.0), dtype=mx.float32)
        if sc.get("active", False) and g_all is not None:
            gt = g_all[g_ptr]; g_ptr += 1
            lp_n = mx.log(pp_none + eps) + mx.tanh(gt[0])
            lo_n = mx.log(op_none + eps) + mx.tanh(gt[1])
            sp = mx.exp(0.3 * mx.tanh(gt[2]))
            so = mx.exp(0.3 * mx.tanh(gt[3]))
            p_all = mx.softmax(mx.concatenate([mx.log(pp_loc + eps) * sp, lp_n[None]], axis=0))
            o_all = mx.softmax(mx.concatenate([mx.log(op_loc + eps) * so, lo_n[None]], axis=0))
            pp_loc, pp_none = p_all[:L], p_all[L]
            op_loc, op_none = o_all[:L], o_all[L]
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


class TemporalMMSinglePassCartridge(nn.Module):
    """Single-Pass Unreliable-Narrator Cartridge (~1.06 MB FP16): 1 forward/claim -> 10 logits."""
    def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(d_hid, 10)
        self.lam_lie_g = mx.array(0.5)
        self.lam_lie_i = mx.array(2.0)

    def forward_claims(self, H: mx.array, training: bool = False) -> mx.array:
        z = nn.gelu(self.ln(self.fc1(H)))
        if training:
            z = self.drop(z)
        return self.fc2(z)


class TemporalMMHybridCartridge(nn.Module):
    """Hybrid Residual Unreliable-Narrator Cartridge (~1.06 MB FP16): adjusts cached Soft-IR."""
    def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(d_hid, 10)  # residual logits added to log(cached_probs)
        self.lam_lie_g = mx.array(0.5)
        self.lam_lie_i = mx.array(2.0)
        self.self_disc_logit = mx.array(0.0)

    def forward_claims(self, H: mx.array, training: bool = False) -> mx.array:
        z = nn.gelu(self.ln(self.fc1(H)))
        if training:
            z = self.drop(z)
        return self.fc2(z)


def _mm_factor_energy(w_self, pm, pv, po, lam_g, lam_i, self_disc, tau):
    eps = 1e-4
    def _costs(p):
        c0 = -mx.log(p[:, 0] + 0.5 * p[:, 2] + eps)
        c1 = -mx.log(p[:, 1] + 0.5 * p[:, 2] + eps)
        m = mx.minimum(c0, c1)
        return c0 - m, c1 - m
    cm0, cm1 = _costs(pm); cv0, cv1 = _costs(pv); co0, co1 = _costs(po)
    w_obj = 1.0 - w_self
    c_true = cm1 + cv1 + co1
    g_e = softmin_vec(mx.stack([mx.sum((w_obj + (1.0 - self_disc) * w_self) * c_true) + lam_g, mx.sum(c_true)]), tau=tau)
    inn_opts = []
    for M in (0, 1):
        for V in (0, 1):
            for O in (0, 1):
                if M == 1 and V == 1 and O == 1:
                    continue
                ct = (cm1 if M else cm0) + (cv1 if V else cv0) + (co1 if O else co0)
                inn_opts.append(mx.sum(ct))
                inn_opts.append(mx.sum((w_obj + (1.0 - self_disc) * w_self) * ct) + lam_i)
    return g_e, softmin_vec(mx.stack(inn_opts), tau=tau)


def mm_energy(model, sus_H, sus_base=None, tau: float = 0.4, training: bool = False) -> mx.array:
    lam_g = mx.maximum(model.lam_lie_g, 0.05)
    lam_i = mx.maximum(model.lam_lie_i, 0.1)
    self_disc = mx.sigmoid(model.self_disc_logit) if hasattr(model, "self_disc_logit") else mx.array(0.5)
    g_es, i_es = [], []
    for s_idx, Hs in enumerate(sus_H):
        if Hs.shape[0] == 0:
            g_es.append(mx.array(0.0)); i_es.append(mx.array(0.0)); continue
        out = model.forward_claims(Hs, training=training)
        if sus_base is None:
            ws = mx.sigmoid(out[:, 0])
            pm = mx.softmax(out[:, 1:4], axis=-1)
            pv = mx.softmax(out[:, 4:7], axis=-1)
            po = mx.softmax(out[:, 7:10], axis=-1)
        else:
            b_ws, b_pm, b_pv, b_po = sus_base[s_idx]
            eps = 1e-4
            ws = mx.sigmoid(mx.log((b_ws + eps) / (1.0 - b_ws + eps)) + 0.5 * mx.tanh(out[:, 0]))
            pm = mx.softmax(mx.log(b_pm + eps) + 0.7 * mx.tanh(out[:, 1:4]), axis=-1)
            pv = mx.softmax(mx.log(b_pv + eps) + 0.7 * mx.tanh(out[:, 4:7]), axis=-1)
            po = mx.softmax(mx.log(b_po + eps) + 0.7 * mx.tanh(out[:, 7:10]), axis=-1)
        ge, ie = _mm_factor_energy(ws, pm, pv, po, lam_g, lam_i, self_disc, tau)
        g_es.append(ge); i_es.append(ie)
    return mx.stack([g_es[0] + i_es[1], g_es[1] + i_es[0]])


class TemporalTACartridge(nn.Module):
    """Single-Pass Role-Synergy Cartridge (~1.05 MB FP16) for MuSR team_allocation."""
    def __init__(self, d_in: int = 2048, d_hid: int = 256, drop: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)
        self.fc2_skill = nn.Linear(d_hid, 3)  # (poor, good, neutral)
        self.fc2_pair = nn.Linear(d_hid, 3)   # (clash, syn, neutral)
        self.lam_syn = mx.array(1.0)
        self.lam_skill = mx.array(1.0)

    def _trunk(self, h: mx.array, training: bool) -> mx.array:
        z = nn.gelu(self.ln(self.fc1(h)))
        return self.drop(z) if training else z

    def skill_probs(self, h: mx.array, base: mx.array | None = None, training: bool = False) -> mx.array:
        lg = self.fc2_skill(self._trunk(h, training))
        if base is not None:
            return mx.softmax(mx.log(base + 1e-4) + 0.7 * mx.tanh(lg), axis=-1)
        return mx.softmax(lg, axis=-1)

    def pair_probs(self, h: mx.array, base: mx.array | None = None, training: bool = False) -> mx.array:
        lg = self.fc2_pair(self._trunk(h, training))
        if base is not None:
            return mx.softmax(mx.log(base + 1e-4) + 0.7 * mx.tanh(lg), axis=-1)
        return mx.softmax(lg, axis=-1)


def ta_energy(model: TemporalTACartridge, item: Dict[str, Any], hs_s: mx.array, hs_p: mx.array, s_keys: List[str], p_keys: List[str], use_hybrid: bool, training: bool) -> mx.array:
    eps = 1e-4
    b_s = mx.array([item["skill_probs"][k] for k in s_keys], dtype=mx.float32) if use_hybrid else None
    b_p = mx.array([item["pair_probs"][k] for k in p_keys], dtype=mx.float32) if use_hybrid else None
    ps = model.skill_probs(hs_s, base=b_s, training=training)  # (S, 3)
    pp = model.pair_probs(hs_p, base=b_p, training=training)   # (P, 3)
    s_map = {k: i for i, k in enumerate(s_keys)}
    p_map = {k: i for i, k in enumerate(p_keys)}

    def _c(row):
        c0 = -mx.log(row[0] + 0.5 * row[2] + eps)
        c1 = -mx.log(row[1] + 0.5 * row[2] + eps)
        m = mx.minimum(c0, c1)
        return c0 - m, c1 - m

    lam_sk = mx.maximum(model.lam_skill, 0.05)
    lam_sy = mx.maximum(model.lam_syn, 0.05)
    es = []
    for assign in item["choices"]:
        e = mx.array(0.0)
        for p, r in assign.items():
            _, cg = _c(ps[s_map[f"{p}||{r}"]])
            e = e + lam_sk * cg
        people = sorted(assign.keys())
        for p1, p2 in combinations(people, 2):
            c_cl, c_sy = _c(pp[p_map[f"{p1}||{p2}"]])
            e = e + lam_sy * (c_sy if assign[p1] == assign[p2] else c_cl)
        es.append(e)
    return mx.stack(es)


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def run_op(op_cache, op_rows, op_h) -> Dict[str, Any]:
    print("\n=== [OP n=256] 4-Fold Story-Disjoint CV: ZS vs No-Graph MLP vs Hybrid Cartridge ===", flush=True)
    h2s, row_story = {}, []
    for r in op_rows:
        nh = _nar_hash(r["narrative"])
        row_story.append(h2s.setdefault(nh, len(h2s)))
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(h2s))
    folds = [set(int(x) for x in perm[k * 16 : (k + 1) * 16]) for k in range(4)]

    H_row, H_mean = [], []
    for ri in range(len(op_rows)):
        it = op_cache[str(ri)]
        vecs = [op_h["H"][op_h["idx_map"][f"{ri}_{sc['scene_idx']}"]] for sc in it["scenes"] if sc.get("active", False)]
        arr = np.stack(vecs, axis=0) if vecs else np.zeros((0, 2048), dtype=np.float32)
        H_row.append(mx.array(arr))
        H_mean.append(arr.mean(axis=0) if len(arr) else np.zeros(2048, dtype=np.float32))
    X_mean = np.stack(H_mean, axis=0)
    golds = [int(op_cache[str(i)]["answer_index"]) for i in range(len(op_rows))]
    zs_def = [solve_temporal_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_cache[str(i)]["scenes"]], op_cache[str(i)]["choices"])[0] for i in range(len(op_rows))]

    oof_ng, oof_hyb = [0] * len(op_rows), [0] * len(op_rows)
    for k, held in enumerate(folds):
        tr = [i for i in range(len(op_rows)) if row_story[i] not in held]
        va = [i for i in range(len(op_rows)) if row_story[i] in held]
        mx.random.seed(100 + k); np.random.seed(100 + k)

        # No-Graph MLP Control (mean-pooled h -> 5 choices masked to L)
        ng = NoGraphPoolMLP(2048, 256, 5, 0.35)
        opt_ng = optim.AdamW(learning_rate=1e-3, weight_decay=5e-2)
        for _ in range(15):
            np.random.shuffle(tr)
            for s in range(0, len(tr), 16):
                bi = tr[s : s + 16]
                def l_ng(m):
                    losses = []
                    lg = m(mx.array(X_mean[bi]), training=True)
                    for j, ri in enumerate(bi):
                        L = len(op_cache[str(ri)]["choices"])
                        losses.append(nn.losses.cross_entropy(lg[j : j + 1, :L], mx.array([golds[ri]], dtype=mx.int32))[0])
                    return mx.mean(mx.stack(losses))
                _, g = nn.value_and_grad(ng, l_ng)(ng)
                opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
        lg_v = ng(mx.array(X_mean[va]), training=False); mx.eval(lg_v)
        for j, ri in enumerate(va):
            L = len(op_cache[str(ri)]["choices"])
            oof_ng[ri] = int(np.argmax(np.array(lg_v[j, :L].tolist())))

        # Hybrid Residual Cartridge
        m = TemporalOPCartridge()
        opt = optim.AdamW(learning_rate=5e-4, weight_decay=3e-2)
        for _ in range(6):
            np.random.shuffle(tr)
            for s in range(0, len(tr), 8):
                bi = tr[s : s + 8]
                def bl(mm):
                    return mx.mean(mx.stack([nn.losses.cross_entropy(-op_soft_energy(mm, op_cache[str(ri)], H_row[ri], 0.35, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
                _, g = nn.value_and_grad(m, bl)(m)
                opt.update(m, g); mx.eval(m.parameters(), opt.state)
        for ri in va:
            e = op_soft_energy(m, op_cache[str(ri)], H_row[ri], 0.20, False); mx.eval(e)
            oof_hyb[ri] = int(np.argmin(np.array(e.tolist())))
        print(f"  OP Fold {k}: NoGraph={sum(oof_ng[i]==golds[i] for i in va)}/{len(va)} | HybridCart={sum(oof_hyb[i]==golds[i] for i in va)}/{len(va)}", flush=True)

    # Full-fit export FP16
    fm = TemporalOPCartridge(); opt = optim.AdamW(learning_rate=5e-4, weight_decay=3e-2)
    ai = list(range(len(op_rows)))
    for _ in range(6):
        np.random.shuffle(ai)
        for s in range(0, len(ai), 8):
            bi = ai[s : s + 8]
            def bl(mm):
                return mx.mean(mx.stack([nn.losses.cross_entropy(-op_soft_energy(mm, op_cache[str(ri)], H_row[ri], 0.35, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
            _, g = nn.value_and_grad(fm, bl)(fm); opt.update(fm, g); mx.eval(fm.parameters(), opt.state)
    sz = _save_fp16(fm, CART_OUT_DIR / "op_temporal_cartridge_fp16.safetensors")

    pmap = {"ZS_SoftBus_Def": zs_def, "NoGraph_MLP": oof_ng, "Hybrid_Cartridge": oof_hyb}
    cis, ps = cluster_bootstrap_acc_and_paired_p(pmap, golds, row_story, "Hybrid_Cartridge")
    res = {
        "n": len(golds), "n_clusters": len(h2s), "size_mb": round(sz, 3),
        "methods": {k: {"correct": sum(a == b for a, b in zip(v, golds)), "accuracy": round(float(np.mean([a == b for a, b in zip(v, golds)])), 4), "cluster_ci95": cis[k], "cluster_p_vs_hybrid": ps.get(k)} for k, v in pmap.items()},
    }
    print("  -> OP OOF:", res["methods"], flush=True)
    return res


def run_mm(mm_cache, mm_rows, mm_h) -> Dict[str, Any]:
    print("\n=== [MM n=250] 4-Fold Pair-Disjoint CV: ZS vs No-Graph MLP vs Single-Pass & Hybrid Cartridges ===", flush=True)
    pm, row_pair = {}, []
    for r in mm_rows:
        row_pair.append(pm.setdefault(tuple(sorted(r["choices"])), len(pm)))
    npairs = len(pm)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(npairs)
    ch = max(1, npairs // 4)
    folds = [set(int(x) for x in perm[k * ch : (npairs if k == 3 else (k + 1) * ch)]) for k in range(4)]

    H_row, base_row, X_diff = [], [], []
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
        H_row.append(ps); base_row.append(bs)
        X_diff.append(means[0] - means[1])
    X_diff = np.stack(X_diff, axis=0)
    golds = [int(mm_cache[str(i)]["answer_index"]) for i in range(len(mm_rows))]
    zs_def = [solve_unreliable_narrator_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]])[0] for i in range(len(mm_rows))]

    oof_ng, oof_sp, oof_hyb = [0] * len(mm_rows), [0] * len(mm_rows), [0] * len(mm_rows)
    for k, held in enumerate(folds):
        tr = [i for i in range(len(mm_rows)) if row_pair[i] not in held]
        va = [i for i in range(len(mm_rows)) if row_pair[i] in held]
        mx.random.seed(200 + k); np.random.seed(200 + k)

        # No-Graph MLP Control (diff of pooled suspect embeddings -> 2 logits)
        ng = NoGraphPoolMLP(2048, 256, 2, 0.35)
        opt_ng = optim.AdamW(learning_rate=1e-3, weight_decay=5e-2)
        for _ in range(15):
            np.random.shuffle(tr)
            for s in range(0, len(tr), 16):
                bi = tr[s : s + 16]
                def l_ng(m):
                    return nn.losses.cross_entropy(m(mx.array(X_diff[bi]), training=True), mx.array([golds[i] for i in bi], dtype=mx.int32), reduction="mean")
                _, g = nn.value_and_grad(ng, l_ng)(ng); opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
        lg_v = ng(mx.array(X_diff[va]), training=False); mx.eval(lg_v)
        for j, ri in enumerate(va):
            oof_ng[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

        # Single-Pass Cartridge (1 forward/claim -> 10 Soft-IR logits!)
        sp = TemporalMMSinglePassCartridge()
        opt_sp = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
        for _ in range(8):
            np.random.shuffle(tr)
            for s in range(0, len(tr), 8):
                bi = tr[s : s + 8]
                def bl(mm):
                    return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row[ri], None, 0.4, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
                _, g = nn.value_and_grad(sp, bl)(sp); opt_sp.update(sp, g); mx.eval(sp.parameters(), opt_sp.state)
        for ri in va:
            e = mm_energy(sp, H_row[ri], None, 0.2, False); mx.eval(e)
            oof_sp[ri] = int(np.argmin(np.array(e.tolist())))

        # Hybrid Residual Cartridge
        hm = TemporalMMHybridCartridge()
        opt_hm = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
        for _ in range(8):
            np.random.shuffle(tr)
            for s in range(0, len(tr), 8):
                bi = tr[s : s + 8]
                def bl(mm):
                    return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row[ri], base_row[ri], 0.4, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
                _, g = nn.value_and_grad(hm, bl)(hm); opt_hm.update(hm, g); mx.eval(hm.parameters(), opt_hm.state)
        for ri in va:
            e = mm_energy(hm, H_row[ri], base_row[ri], 0.2, False); mx.eval(e)
            oof_hyb[ri] = int(np.argmin(np.array(e.tolist())))
        print(f"  MM Fold {k}: NoGraph={sum(oof_ng[i]==golds[i] for i in va)}/{len(va)} | SinglePass={sum(oof_sp[i]==golds[i] for i in va)}/{len(va)} | HybridCart={sum(oof_hyb[i]==golds[i] for i in va)}/{len(va)}", flush=True)

    # Full-fit export FP16 (both cartridges!)
    fsp = TemporalMMSinglePassCartridge(); osp = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
    fhm = TemporalMMHybridCartridge(); ohm = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
    ai = list(range(len(mm_rows)))
    for _ in range(8):
        np.random.shuffle(ai)
        for s in range(0, len(ai), 8):
            bi = ai[s : s + 8]
            def bls(mm):
                return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row[ri], None, 0.4, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
            def blh(mm):
                return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(mm, H_row[ri], base_row[ri], 0.4, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
            _, gs = nn.value_and_grad(fsp, bls)(fsp); osp.update(fsp, gs)
            _, gh = nn.value_and_grad(fhm, blh)(fhm); ohm.update(fhm, gh)
            mx.eval(fsp.parameters(), osp.state, fhm.parameters(), ohm.state)
    sz_sp = _save_fp16(fsp, CART_OUT_DIR / "mm_singlepass_cartridge_fp16.safetensors")
    sz_hm = _save_fp16(fhm, CART_OUT_DIR / "mm_hybrid_cartridge_fp16.safetensors")

    pmap = {"ZS_SoftBus_Def": zs_def, "NoGraph_MLP": oof_ng, "SinglePass_Cartridge": oof_sp, "Hybrid_Cartridge": oof_hyb}
    cis, ps = cluster_bootstrap_acc_and_paired_p(pmap, golds, row_pair, "Hybrid_Cartridge")
    res = {
        "n": len(golds), "n_clusters": npairs, "size_mb_singlepass": round(sz_sp, 3), "size_mb_hybrid": round(sz_hm, 3),
        "methods": {k: {"correct": sum(a == b for a, b in zip(v, golds)), "accuracy": round(float(np.mean([a == b for a, b in zip(v, golds)])), 4), "cluster_ci95": cis[k], "cluster_p_vs_hybrid": ps.get(k)} for k, v in pmap.items()},
    }
    print("  -> MM OOF:", res["methods"], flush=True)
    return res


def run_ta(ta_cache, ta_rows, ta_h) -> Dict[str, Any]:
    print("\n=== [TA n=250] 4-Fold Story-Disjoint CV: ZS vs No-Graph MLP vs Single-Pass & Hybrid Cartridges ===", flush=True)
    n = len(ta_rows)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(n)
    ch = n // 4
    folds = [set(int(x) for x in perm[k * ch : (n if k == 3 else (k + 1) * ch)]) for k in range(4)]

    s_keys_l, p_keys_l, hs_s_l, hs_p_l, X_mean = [], [], [], [], []
    for ri in range(n):
        it = ta_cache[str(ri)]
        sk = sorted(it["skill_probs"].keys())
        pk = sorted(it["pair_probs"].keys())
        hs = np.stack([ta_h["H_skill"][ta_h["imap_s"][f"{ri}||{k}"]] for k in sk], axis=0)
        hp = np.stack([ta_h["H_pair"][ta_h["imap_p"][f"{ri}||{k}"]] for k in pk], axis=0)
        s_keys_l.append(sk); p_keys_l.append(pk)
        hs_s_l.append(mx.array(hs)); hs_p_l.append(mx.array(hp))
        X_mean.append(np.concatenate([hs, hp], axis=0).mean(axis=0))
    X_mean = np.stack(X_mean, axis=0)
    golds = [int(ta_cache[str(i)]["answer_index"]) for i in range(n)]
    zs_def = [solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(ta_cache[str(i)]))[0] for i in range(n)]

    oof_ng, oof_sp, oof_hyb = [0] * n, [0] * n, [0] * n
    for k, held in enumerate(folds):
        tr = [i for i in range(n) if i not in held]
        va = [i for i in range(n) if i in held]
        mx.random.seed(300 + k); np.random.seed(300 + k)

        ng = NoGraphPoolMLP(2048, 256, 3, 0.35)
        opt_ng = optim.AdamW(learning_rate=1e-3, weight_decay=5e-2)
        for _ in range(15):
            np.random.shuffle(tr)
            for s in range(0, len(tr), 16):
                bi = tr[s : s + 16]
                def l_ng(m):
                    return nn.losses.cross_entropy(m(mx.array(X_mean[bi]), training=True), mx.array([golds[i] for i in bi], dtype=mx.int32), reduction="mean")
                _, g = nn.value_and_grad(ng, l_ng)(ng); opt_ng.update(ng, g); mx.eval(ng.parameters(), opt_ng.state)
        lg_v = ng(mx.array(X_mean[va]), training=False); mx.eval(lg_v)
        for j, ri in enumerate(va):
            oof_ng[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

        sp = TemporalTACartridge(); osp = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
        hm = TemporalTACartridge(); ohm = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
        for _ in range(8):
            np.random.shuffle(tr)
            for s in range(0, len(tr), 8):
                bi = tr[s : s + 8]
                def bls(mm):
                    return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_energy(mm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
                def blh(mm):
                    return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_energy(mm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
                _, gs = nn.value_and_grad(sp, bls)(sp); osp.update(sp, gs)
                _, gh = nn.value_and_grad(hm, blh)(hm); ohm.update(hm, gh)
                mx.eval(sp.parameters(), osp.state, hm.parameters(), ohm.state)
        for ri in va:
            es = ta_energy(sp, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, False)
            eh = ta_energy(hm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, False)
            mx.eval(es, eh)
            oof_sp[ri] = int(np.argmin(np.array(es.tolist())))
            oof_hyb[ri] = int(np.argmin(np.array(eh.tolist())))
        print(f"  TA Fold {k}: NoGraph={sum(oof_ng[i]==golds[i] for i in va)}/{len(va)} | SinglePass={sum(oof_sp[i]==golds[i] for i in va)}/{len(va)} | HybridCart={sum(oof_hyb[i]==golds[i] for i in va)}/{len(va)}", flush=True)

    fhm = TemporalTACartridge(); ohm = optim.AdamW(learning_rate=4e-4, weight_decay=5e-2)
    ai = list(range(n))
    for _ in range(8):
        np.random.shuffle(ai)
        for s in range(0, len(ai), 8):
            bi = ai[s : s + 8]
            def blh(mm):
                return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_energy(mm, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, True)[None, :], mx.array([golds[ri]], dtype=mx.int32))[0] for ri in bi]))
            _, gh = nn.value_and_grad(fhm, blh)(fhm); ohm.update(fhm, gh); mx.eval(fhm.parameters(), ohm.state)
    sz = _save_fp16(fhm, CART_OUT_DIR / "ta_hybrid_cartridge_fp16.safetensors")

    pmap = {"ZS_SoftBus_Def": zs_def, "NoGraph_MLP": oof_ng, "SinglePass_Cartridge": oof_sp, "Hybrid_Cartridge": oof_hyb}
    cis, ps = cluster_bootstrap_acc_and_paired_p(pmap, golds, list(range(n)), "Hybrid_Cartridge")
    res = {
        "n": n, "n_clusters": n, "size_mb": round(sz, 3),
        "methods": {k: {"correct": sum(a == b for a, b in zip(v, golds)), "accuracy": round(float(np.mean([a == b for a, b in zip(v, golds)])), 4), "cluster_ci95": cis[k], "cluster_p_vs_hybrid": ps.get(k)} for k, v in pmap.items()},
    }
    print("  -> TA OOF:", res["methods"], flush=True)
    return res


def main() -> None:
    op_rows = load_musr_rows("object_placements.csv")
    mm_rows = load_musr_rows("murder_mystery.csv")
    ta_rows = load_musr_rows("team_allocation.csv")
    op_cache = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text(encoding="utf-8"))
    mm_cache = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text(encoding="utf-8"))
    ta_cache = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text(encoding="utf-8"))

    op_h, mm_h, ta_h = extract_all_hidden_states(op_rows, mm_rows, ta_rows)
    out = {
        "object_placements": run_op(op_cache, op_rows, op_h),
        "murder_mysteries": run_mm(mm_cache, mm_rows, mm_h),
        "team_allocation": run_ta(ta_cache, ta_rows, ta_h),
    }
    out_p = RESULTS_DIR / "gate1_learned_cartridge_summary.json"
    save_json(out_p, out)
    print(f"\n[OK] Saved all 3 splits learned cartridge summary -> {out_p}")


if __name__ == "__main__":
    main()
