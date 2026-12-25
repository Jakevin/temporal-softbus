#!/usr/bin/env python3
"""Gate 7A + M5/M6/M7 Remediation:
  1. [M5] Unified independently-seeded 3-seed (2026-2028) 4-fold OOF Table 2 suite
     across OP, MM, and TA so EVERY control shares ONE canonical Hybrid Cartridge
     reference with zero RNG coupling.
  2. [M6] True dev=0..15 calibrated Llama-3.2-3B-Instruct-4bit OP_CAL_CFG (zero Qwen
     fallback!) evaluated on OP n=120 (16..135) with cluster-bootstrap CIs & p-values.
  3. [M7] Clean archived JSON provenance for Qwen3-1.7B Direct TA n=60, MM compile
     timings, and Llama-3.2-3B online solver latencies.
  4. [Gate 7A] Diagnostic Extraction vs. Graph-Expressivity Decomposition across
     MuSR OP, MM, TA (n=708), ToMi (n=200), and 1.7B -> 3B extractor delta.

Outputs:
  - data/results/gate7_table2_clean_seed.json
  - data/results/gate7_provenance_audit.json
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load as lm_load

TSB_ROOT = Path(__file__).resolve().parent.parent
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro.v2_cross_backbone_gate1 import LLAMA3B_PATH
from repro.v2_learned_cartridge_gate1 import (
    NoGraphPoolMLP,
    TemporalMMHybridCartridge,
    TemporalMMSinglePassCartridge,
    TemporalOPCartridge,
    TemporalTACartridge,
    _nar_hash,
    mm_energy,
    op_soft_energy,
    ta_energy,
)
from repro.v2_musr_gate0 import (
    CACHE_DIR,
    RESULTS_DIR,
    exact_mcnemar_p,
    get_single_token_id,
    load_musr_rows,
)
from repro.v2_musr_gate1 import calibrate_op_on_dev
from repro.v4_external_tomi_and_scale import extract_op_softir_item
from repro.v4_fast_controls_and_stats import (
    NoGraphChoiceMLP,
    NoGraphSeqConv,
    _count_fp16_mb,
    pooled_multiseed_cluster_stats,
)
from repro.v5_external_review_fast import (
    NoGraphMLPSoftIR,
    NoGraphSeqConvSoftIR,
    SharedProjChoiceMLPSoftIR,
    SoftIROnlySeqConv,
)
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

SEEDS = [2026, 2027, 2028]
OP_H_PATH = CACHE_DIR / "musr_op_hidden_256.npz"
MM_H_PATH = CACHE_DIR / "musr_mm_hidden_250.npz"
TA_H_PATH = CACHE_DIR / "musr_ta_hidden_250.npz"
OUT_T2 = RESULTS_DIR / "gate7_table2_clean_seed.json"
OUT_PROV = RESULTS_DIR / "gate7_provenance_audit.json"


def _model_seed(seed: int, fold: int, name: str) -> int:
    digest = hashlib.sha256(f"{seed}:{fold}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % (2**31 - 1)


def _cluster_ci_and_p(
    preds_a: List[int],
    preds_b: List[int],
    gold: List[int],
    clusters: List[int],
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    c_ids = sorted(set(clusters))
    c_map = {c: [] for c in c_ids}
    for i, c in enumerate(clusters):
        c_map[c].append(i)
    a_ok = np.array([1.0 if a == g else 0.0 for a, g in zip(preds_a, gold)], dtype=np.float64)
    b_ok = np.array([1.0 if b == g else 0.0 for b, g in zip(preds_b, gold)], dtype=np.float64)
    diffs, accs_a = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(c_ids), size=len(c_ids))
        idx = [i for p in pick for i in c_map[c_ids[p]]]
        aa = float(a_ok[idx].mean())
        bb = float(b_ok[idx].mean())
        accs_a.append(aa)
        diffs.append(aa - bb)
    diffs_arr = np.asarray(diffs)
    p_two = float(2.0 * min((diffs_arr <= 0.0).mean(), (diffs_arr >= 0.0).mean()))
    p_two = min(max(p_two, 1.0 / n_boot), 1.0)
    return {
        "cluster_ci95": [round(float(np.quantile(accs_a, 0.025)), 4), round(float(np.quantile(accs_a, 0.975)), 4)],
        "cluster_p_two_sided": round(p_two, 5),
        "delta_pp": round(100.0 * float(a_ok.mean() - b_ok.mean()), 2),
    }


def run_m5_clean_table2() -> Dict[str, Any]:
    print("\n=== [M5] Unified Independently-Seeded Table 2 (3 seeds x 4 folds) ===", flush=True)
    t0 = time.perf_counter()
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

    # ----------------- OP -----------------
    h2s, row_story = {}, []
    for r in op_rows:
        row_story.append(h2s.setdefault(_nar_hash(r["narrative"]), len(h2s)))
    H_op, Xir_op, Sir_op = [], [], []
    op_def_preds = []
    for ri in range(len(op_rows)):
        it = op_cache[str(ri)]
        locs = it["choices"]
        sc_objs = [SceneBeliefPotential.from_dict(s) for s in it["scenes"]]
        op_def_preds.append(int(solve_temporal_epistemic_belief(sc_objs, locs)[0]))
        hs, irs = [], []
        for sc in it["scenes"]:
            if not sc.get("active", False):
                continue
            hv = op_h["H"][op_h["idx_map"][f"{ri}_{sc['scene_idx']}"]]
            pvec = [float(sc["phys_probs"].get("NONE", 0.0))] + [float(sc["phys_probs"].get(c, 0.0)) for c in locs] + [0.0] * (5 - len(locs))
            ovec = [float(sc["obs_probs"].get("NONE", 0.0))] + [float(sc["obs_probs"].get(c, 0.0)) for c in locs] + [0.0] * (5 - len(locs))
            hs.append(hv)
            irs.append(np.asarray(pvec + ovec, dtype=np.float32))
        h_arr = np.stack(hs, axis=0) if hs else np.zeros((0, 2048), dtype=np.float32)
        ir_arr = np.stack(irs, axis=0) if irs else np.zeros((0, 12), dtype=np.float32)
        H_op.append(mx.array(h_arr))
        Sir_op.append(mx.array(ir_arr))
        Xir_op.append(mx.array(np.concatenate([h_arr, ir_arr], axis=-1) if len(h_arr) else np.zeros((0, 2060), dtype=np.float32)))
    golds_op = [int(op_cache[str(i)]["answer_index"]) for i in range(len(op_rows))]

    op_oof: Dict[str, List[List[int]]] = {
        k: [] for k in ("ZeroShot_Def", "Hidden_NoGraph", "NoGraph_SoftIR", "SoftIR_Only", "Hybrid_Cartridge")
    }
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(h2s))
        folds = [set(int(x) for x in perm[k * 16 : (k + 1) * 16]) for k in range(4)]
        o_hd, o_ir, o_so, o_hy = [[0] * len(op_rows) for _ in range(4)]
        for k, held in enumerate(folds):
            tr = [i for i in range(len(op_rows)) if row_story[i] not in held]
            va = [i for i in range(len(op_rows)) if row_story[i] in held]

            s_i = _model_seed(seed, k, "op_hidden"); mx.random.seed(s_i); np.random.seed(s_i)
            mh = NoGraphSeqConv(d_in=2048, d_hid=256, n_out=5); oh = optim.AdamW(8e-4, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def lh(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m(H_op[ri], True)[None, :len(op_cache[str(ri)]["choices"])], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(mh, lh)(mh); oh.update(mh, g); mx.eval(mh.parameters(), oh.state)
            for ri in va:
                lg = mh(H_op[ri], False)[:len(op_cache[str(ri)]["choices"])]; mx.eval(lg)
                o_hd[ri] = int(np.argmax(np.array(lg.tolist())))

            s_i = _model_seed(seed, k, "op_ir"); mx.random.seed(s_i); np.random.seed(s_i)
            mi = NoGraphSeqConvSoftIR(); oi = optim.AdamW(8e-4, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def li(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m(Xir_op[ri], True)[None, :len(op_cache[str(ri)]["choices"])], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(mi, li)(mi); oi.update(mi, g); mx.eval(mi.parameters(), oi.state)
            for ri in va:
                lg = mi(Xir_op[ri], False)[:len(op_cache[str(ri)]["choices"])]; mx.eval(lg)
                o_ir[ri] = int(np.argmax(np.array(lg.tolist())))

            s_i = _model_seed(seed, k, "op_so"); mx.random.seed(s_i); np.random.seed(s_i)
            ms = SoftIROnlySeqConv(); os_opt = optim.AdamW(2e-3, weight_decay=2e-2)
            for _ in range(25):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def ls(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m(Sir_op[ri], True)[None, :len(op_cache[str(ri)]["choices"])], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(ms, ls)(ms); os_opt.update(ms, g); mx.eval(ms.parameters(), os_opt.state)
            for ri in va:
                lg = ms(Sir_op[ri], False)[:len(op_cache[str(ri)]["choices"])]; mx.eval(lg)
                o_so[ri] = int(np.argmax(np.array(lg.tolist())))

            s_i = _model_seed(seed, k, "op_hyb"); mx.random.seed(s_i); np.random.seed(s_i)
            mhy = TemporalOPCartridge(); ohy = optim.AdamW(5e-4, weight_decay=3e-2)
            for _ in range(6):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def lhy(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-op_soft_energy(m, op_cache[str(ri)], H_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(mhy, lhy)(mhy); ohy.update(mhy, g); mx.eval(mhy.parameters(), ohy.state)
            for ri in va:
                e = op_soft_energy(mhy, op_cache[str(ri)], H_op[ri], 0.20, False); mx.eval(e)
                o_hy[ri] = int(np.argmin(np.array(e.tolist())))

        op_oof["ZeroShot_Def"].append(list(op_def_preds))
        op_oof["Hidden_NoGraph"].append(o_hd)
        op_oof["NoGraph_SoftIR"].append(o_ir)
        op_oof["SoftIR_Only"].append(o_so)
        op_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  [OP s={seed}] Def={100*np.mean(np.array(op_def_preds)==golds_op):.1f} Hid={100*np.mean(np.array(o_hd)==golds_op):.1f} IR={100*np.mean(np.array(o_ir)==golds_op):.1f} SO={100*np.mean(np.array(o_so)==golds_op):.1f} Hyb={100*np.mean(np.array(o_hy)==golds_op):.1f}", flush=True)
    op_stats = pooled_multiseed_cluster_stats(op_oof, golds_op, row_story, "Hybrid_Cartridge")

    # ----------------- MM -----------------
    pm, row_pair = {}, []
    for r in mm_rows:
        row_pair.append(pm.setdefault(tuple(sorted(r["choices"])), len(pm)))
    npairs = len(pm)
    H_row_mm, base_row_mm, X_hd_mm, X_ir_mm = [], [], [], []
    mm_def_preds = []
    for ri in range(len(mm_rows)):
        it = mm_cache[str(ri)]
        cls = [SuspectSceneClaim.from_dict(c) for c in it["claims"]]
        mm_def_preds.append(int(solve_unreliable_narrator_whodunit(it["suspects"], cls)[0]))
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
                ir_means.append(np.zeros(10, dtype=np.float32))
                bs.append(None)
        H_row_mm.append(ps)
        base_row_mm.append(bs)
        X_hd_mm.append(means[0] - means[1])
        X_ir_mm.append(np.concatenate([means[0] - means[1], ir_means[0] - ir_means[1]], axis=0))
    X_hd_mm_np = np.stack(X_hd_mm, axis=0)
    X_ir_mm_np = np.stack(X_ir_mm, axis=0)
    golds_mm = [int(mm_cache[str(i)]["answer_index"]) for i in range(len(mm_rows))]

    mm_oof: Dict[str, List[List[int]]] = {
        k: [] for k in ("ZeroShot_Def", "Hidden_NoGraph", "NoGraph_SoftIR", "SinglePass", "Hybrid_Cartridge")
    }
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(npairs)
        ch = max(1, npairs // 4)
        folds = [set(int(x) for x in perm[k * ch : (npairs if k == 3 else (k + 1) * ch)]) for k in range(4)]
        o_hd, o_ir, o_sp, o_hy = [[0] * len(mm_rows) for _ in range(4)]
        for k, held in enumerate(folds):
            tr = [i for i in range(len(mm_rows)) if row_pair[i] not in held]
            va = [i for i in range(len(mm_rows)) if row_pair[i] in held]

            s_i = _model_seed(seed, k, "mm_hidden"); mx.random.seed(s_i); np.random.seed(s_i)
            mh = NoGraphPoolMLP(d_in=2048, d_hid=256, n_out=2); oh = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def lh(m):
                        return nn.losses.cross_entropy(m(mx.array(X_hd_mm_np[bi]), True), mx.array([golds_mm[i] for i in bi], dtype=mx.int32), reduction="mean")
                    _, g = nn.value_and_grad(mh, lh)(mh); oh.update(mh, g); mx.eval(mh.parameters(), oh.state)
            lg_v = mh(mx.array(X_hd_mm_np[va]), False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                o_hd[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

            s_i = _model_seed(seed, k, "mm_ir"); mx.random.seed(s_i); np.random.seed(s_i)
            mi = NoGraphMLPSoftIR(); oi = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def li(m):
                        return nn.losses.cross_entropy(m(mx.array(X_ir_mm_np[bi]), True), mx.array([golds_mm[i] for i in bi], dtype=mx.int32), reduction="mean")
                    _, g = nn.value_and_grad(mi, li)(mi); oi.update(mi, g); mx.eval(mi.parameters(), oi.state)
            lg_v = mi(mx.array(X_ir_mm_np[va]), False); mx.eval(lg_v)
            for j, ri in enumerate(va):
                o_ir[ri] = int(np.argmax(np.array(lg_v[j].tolist())))

            s_i = _model_seed(seed, k, "mm_sp"); mx.random.seed(s_i); np.random.seed(s_i)
            msp = TemporalMMSinglePassCartridge(); osp = optim.AdamW(4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def lsp(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(m, H_row_mm[ri], None, 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(msp, lsp)(msp); osp.update(msp, g); mx.eval(msp.parameters(), osp.state)
            for ri in va:
                e = mm_energy(msp, H_row_mm[ri], None, 0.2, False); mx.eval(e)
                o_sp[ri] = int(np.argmin(np.array(e.tolist())))

            s_i = _model_seed(seed, k, "mm_hyb"); mx.random.seed(s_i); np.random.seed(s_i)
            mhy = TemporalMMHybridCartridge(); ohy = optim.AdamW(4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def lhy(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-mm_energy(m, H_row_mm[ri], base_row_mm[ri], 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(mhy, lhy)(mhy); ohy.update(mhy, g); mx.eval(mhy.parameters(), ohy.state)
            for ri in va:
                e = mm_energy(mhy, H_row_mm[ri], base_row_mm[ri], 0.2, False); mx.eval(e)
                o_hy[ri] = int(np.argmin(np.array(e.tolist())))

        mm_oof["ZeroShot_Def"].append(list(mm_def_preds))
        mm_oof["Hidden_NoGraph"].append(o_hd)
        mm_oof["NoGraph_SoftIR"].append(o_ir)
        mm_oof["SinglePass"].append(o_sp)
        mm_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  [MM s={seed}] Def={100*np.mean(np.array(mm_def_preds)==golds_mm):.1f} Hid={100*np.mean(np.array(o_hd)==golds_mm):.1f} IR={100*np.mean(np.array(o_ir)==golds_mm):.1f} SP={100*np.mean(np.array(o_sp)==golds_mm):.1f} Hyb={100*np.mean(np.array(o_hy)==golds_mm):.1f}", flush=True)
    mm_stats = pooled_multiseed_cluster_stats(mm_oof, golds_mm, row_pair, "Hybrid_Cartridge")

    # ----------------- TA -----------------
    n_ta = len(ta_rows)
    s_keys_l, p_keys_l, hs_s_l, hs_p_l, c_sk_l, c_pr_l, c_ir_l = [], [], [], [], [], [], []
    ta_def_preds = []
    for ri in range(n_ta):
        it = ta_cache[str(ri)]
        ta_def_preds.append(int(solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(it))[0]))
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

    ta_oof: Dict[str, List[List[int]]] = {
        k: [] for k in ("ZeroShot_Def", "Hidden_NoGraph", "NoGraph_SoftIR", "SinglePass", "Hybrid_Cartridge")
    }
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_ta)
        ch = n_ta // 4
        folds = [set(int(x) for x in perm[k * ch : (n_ta if k == 3 else (k + 1) * ch)]) for k in range(4)]
        o_hd, o_ir, o_sp, o_hy = [[0] * n_ta for _ in range(4)]
        for k, held in enumerate(folds):
            tr = [i for i in range(n_ta) if i not in held]
            va = [i for i in range(n_ta) if i in held]

            s_i = _model_seed(seed, k, "ta_hidden"); mx.random.seed(s_i); np.random.seed(s_i)
            mh = NoGraphChoiceMLP(); oh = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def lh(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m.score_choices(c_sk_l[ri], c_pr_l[ri], True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(mh, lh)(mh); oh.update(mh, g); mx.eval(mh.parameters(), oh.state)
            for ri in va:
                sc = mh.score_choices(c_sk_l[ri], c_pr_l[ri], False); mx.eval(sc)
                o_hd[ri] = int(np.argmax(np.array(sc.tolist())))

            s_i = _model_seed(seed, k, "ta_ir"); mx.random.seed(s_i); np.random.seed(s_i)
            mi = SharedProjChoiceMLPSoftIR(); oi = optim.AdamW(1e-3, weight_decay=5e-2)
            for _ in range(15):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 16):
                    bi = tr[s : s + 16]
                    def li(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(m.score_choices(c_sk_l[ri], c_pr_l[ri], c_ir_l[ri], True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(mi, li)(mi); oi.update(mi, g); mx.eval(mi.parameters(), oi.state)
            for ri in va:
                sc = mi.score_choices(c_sk_l[ri], c_pr_l[ri], c_ir_l[ri], False); mx.eval(sc)
                o_ir[ri] = int(np.argmax(np.array(sc.tolist())))

            s_i = _model_seed(seed, k, "ta_sp"); mx.random.seed(s_i); np.random.seed(s_i)
            msp = TemporalTACartridge(); osp = optim.AdamW(4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def lsp(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_energy(m, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(msp, lsp)(msp); osp.update(msp, g); mx.eval(msp.parameters(), osp.state)
            for ri in va:
                e = ta_energy(msp, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], False, False); mx.eval(e)
                o_sp[ri] = int(np.argmin(np.array(e.tolist())))

            s_i = _model_seed(seed, k, "ta_hyb"); mx.random.seed(s_i); np.random.seed(s_i)
            mhy = TemporalTACartridge(); ohy = optim.AdamW(4e-4, weight_decay=5e-2)
            for _ in range(8):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def lhy(m):
                        return mx.mean(mx.stack([nn.losses.cross_entropy(-ta_energy(m, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0] for ri in bi]))
                    _, g = nn.value_and_grad(mhy, lhy)(mhy); ohy.update(mhy, g); mx.eval(mhy.parameters(), ohy.state)
            for ri in va:
                e = ta_energy(mhy, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, False); mx.eval(e)
                o_hy[ri] = int(np.argmin(np.array(e.tolist())))

        ta_oof["ZeroShot_Def"].append(list(ta_def_preds))
        ta_oof["Hidden_NoGraph"].append(o_hd)
        ta_oof["NoGraph_SoftIR"].append(o_ir)
        ta_oof["SinglePass"].append(o_sp)
        ta_oof["Hybrid_Cartridge"].append(o_hy)
        print(f"  [TA s={seed}] Def={100*np.mean(np.array(ta_def_preds)==golds_ta):.1f} Hid={100*np.mean(np.array(o_hd)==golds_ta):.1f} IR={100*np.mean(np.array(o_ir)==golds_ta):.1f} SP={100*np.mean(np.array(o_sp)==golds_ta):.1f} Hyb={100*np.mean(np.array(o_hy)==golds_ta):.1f}", flush=True)
    ta_stats = pooled_multiseed_cluster_stats(ta_oof, golds_ta, list(range(n_ta)), "Hybrid_Cartridge")

    return {
        "seeds": SEEDS,
        "seeding_protocol": "independent sha256(seed:fold:model_name) per model and fold (zero RNG coupling)",
        "sizes_fp16_mb": {
            "SeqConv_SoftIR": _count_fp16_mb(NoGraphSeqConvSoftIR()),
            "SoftIR_Only_SeqConv": _count_fp16_mb(SoftIROnlySeqConv()),
            "MLP_SoftIR": _count_fp16_mb(NoGraphMLPSoftIR()),
            "ChoiceMLP_SoftIR": _count_fp16_mb(SharedProjChoiceMLPSoftIR()),
            "OP_Hybrid": _count_fp16_mb(TemporalOPCartridge()),
            "MM_Hybrid": _count_fp16_mb(TemporalMMHybridCartridge()),
            "MM_SinglePass": _count_fp16_mb(TemporalMMSinglePassCartridge()),
            "TA_Hybrid": _count_fp16_mb(TemporalTACartridge()),
        },
        "op": op_stats,
        "mm": mm_stats,
        "ta": ta_stats,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def run_m6_m7_and_gate7a() -> Dict[str, Any]:
    print("\n=== [M6] True Llama-3.2-3B dev=0..15 OP_CAL_CFG on OP n=120 + [M7] Provenance + [Gate 7A] Diagnostics ===", flush=True)
    op_rows = load_musr_rows("object_placements.csv")
    mm_rows = load_musr_rows("murder_mystery.csv")
    ta_rows = load_musr_rows("team_allocation.csv")
    op_cache = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text())
    mm_cache = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_cache = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())
    ta_base = json.loads((CACHE_DIR / "musr_ta_baselines_full.json").read_text())
    op120_cache = json.loads((CACHE_DIR / "op_120_cross_backbone.json").read_text())
    g4 = json.loads((RESULTS_DIR / "gate4_tomi_and_scale.json").read_text())
    cb = json.loads((RESULTS_DIR / "gate1_cross_backbone_summary.json").read_text())

    # M7: Archive exact Qwen3-1.7B Direct TA n=60 (16..75)
    ta_dir_60 = [ta_base[str(i)]["direct"] for i in range(16, 76)]
    ta_dir_60_acc = float(np.mean([d["pred"] == ta_rows[i]["answer_index"] for d, i in zip(ta_dir_60, range(16, 76))]))
    ta_dir_60_ms = float(np.mean([d["ms"] for d in ta_dir_60]))

    # M7: Online solver latencies on n=60 slice
    t0 = time.perf_counter()
    for i in range(16, 76):
        solve_temporal_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_cache[str(i)]["scenes"]], op_cache[str(i)]["choices"])
    op_solve_ms = 1000.0 * (time.perf_counter() - t0) / 60.0

    t0 = time.perf_counter()
    for i in range(16, 76):
        solve_unreliable_narrator_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]])
    mm_solve_ms = 1000.0 * (time.perf_counter() - t0) / 60.0

    t0 = time.perf_counter()
    for i in range(16, 76):
        solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(ta_cache[str(i)]))
    ta_solve_ms = 1000.0 * (time.perf_counter() - t0) / 60.0

    # M6: True Llama-3.2-3B dev=0..15 calibration (ZERO Qwen fallback!)
    m6_ckpt = RESULTS_DIR / ".gate7_m6_llama_ckpt.json"
    if m6_ckpt.exists():
        ck = json.loads(m6_ckpt.read_text())
        llama_op_cfg = ck["llama_op_cfg"]
        llama_dev_acc = ck["llama_dev_acc"]
        llama_ext_ms = ck["llama_ext_ms"]
        llama_preds_hard = ck["llama_preds_hard"]
        llama_preds_def = ck["llama_preds_def"]
        llama_preds_cal = ck["llama_preds_cal"]
        all_idx = list(range(16, 136))
    else:
        print("  Loading Llama-3.2-3B-Instruct-4bit for true dev=0..15 OP calibration + OP 16..135...", flush=True)
        model, tok = lm_load(LLAMA3B_PATH)
        cand_map = {t: get_single_token_id(tok, t) for t in ["A", "B", "C", "D", "E", "F", "Yes", "No"]}
        llama_dev_items = [extract_op_softir_item(model, tok, op_rows[i], cand_map) for i in range(0, 16)]
        llama_op_cfg, llama_dev_acc = calibrate_op_on_dev(llama_dev_items)
        print(f"  Llama-3.2-3B true dev=0..15 OP cfg={llama_op_cfg} (dev={llama_dev_acc}/16)", flush=True)

        all_idx = list(range(16, 136))
        llama_preds_def, llama_preds_cal, llama_preds_hard, llama_ext_ms = [], [], [], []
        for j, idx in enumerate(all_idx):
            te = time.perf_counter()
            ir = extract_op_softir_item(model, tok, op_rows[idx], cand_map)
            llama_ext_ms.append(1000.0 * (time.perf_counter() - te))
            sc = [SceneBeliefPotential.from_dict(s) for s in ir["scenes"]]
            llama_preds_hard.append(int(hard_state_epistemic_belief(sc, ir["choices"])[0]))
            llama_preds_def.append(int(solve_temporal_epistemic_belief(sc, ir["choices"])[0]))
            llama_preds_cal.append(int(solve_temporal_epistemic_belief(sc, ir["choices"], **llama_op_cfg)[0]))
            if (j + 1) % 30 == 0:
                print(f"    [Llama OP120 true-cal] {j+1}/120 ({np.mean(llama_ext_ms):.0f} ms/q)", flush=True)
        del model, tok
        mx.clear_cache()
        gc.collect()
        m6_ckpt.write_text(json.dumps({
            "llama_op_cfg": llama_op_cfg,
            "llama_dev_acc": int(llama_dev_acc),
            "llama_ext_ms": llama_ext_ms,
            "llama_preds_hard": llama_preds_hard,
            "llama_preds_def": llama_preds_def,
            "llama_preds_cal": llama_preds_cal,
        }))

    golds_120 = [op_rows[i]["answer_index"] for i in all_idx]
    h2c, clusters_120 = {}, []
    for i in all_idx:
        clusters_120.append(h2c.setdefault(_nar_hash(op_rows[i]["narrative"]), len(h2c)))
    q27_preds = op120_cache["qwen27b_op_120"]["preds"]
    def_stats = _cluster_ci_and_p(llama_preds_def, q27_preds, golds_120, clusters_120)
    cal_stats = _cluster_ci_and_p(llama_preds_cal, q27_preds, golds_120, clusters_120)
    hard_stats = _cluster_ci_and_p(llama_preds_hard, q27_preds, golds_120, clusters_120)

    # Gate 7A: Diagnostic Extraction vs Graph-Expressivity Decomposition
    op_hard_all = sum(hard_state_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_cache[str(i)]["scenes"]], op_cache[str(i)]["choices"])[0] == op_rows[i]["answer_index"] for i in range(16, 256))
    op_cal_all = sum(solve_temporal_epistemic_belief([SceneBeliefPotential.from_dict(s) for s in op_cache[str(i)]["scenes"]], op_cache[str(i)]["choices"], lam_move=0.2, lam_obs=0.2, lam_phys=3.0, lam_init=0.5, obs_bias=-0.5, move_bias=-0.5)[0] == op_rows[i]["answer_index"] for i in range(16, 256))
    mm_hard_all = sum(hard_sat_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]])[0] == mm_rows[i]["answer_index"] for i in range(16, 250))
    mm_cal_all = sum(solve_unreliable_narrator_whodunit(mm_cache[str(i)]["suspects"], [SuspectSceneClaim.from_dict(c) for c in mm_cache[str(i)]["claims"]], lam_lie_guilty=0.6, lam_lie_innocent=1.8, lam_uniq=1e6, self_discount_weight=0.5)[0] == mm_rows[i]["answer_index"] for i in range(16, 250))
    ta_hard_all = sum(hard_sat_team_allocation(TeamAllocationPotential.from_dict(ta_cache[str(i)]))[0] == ta_rows[i]["answer_index"] for i in range(16, 250))
    ta_cal_all = sum(solve_team_allocation_soft_energy(TeamAllocationPotential.from_dict(ta_cache[str(i)]), lam_syn=1.0, lam_skill=0.5, pair_conflict_boost=1.0)[0] == ta_rows[i]["answer_index"] for i in range(16, 250))

    g1_full = json.loads((RESULTS_DIR / "gate1_musr_full_summary.json").read_text())
    g1_op_ms_q = float(g1_full["tasks"]["object_placements"]["extract_offline_ms"])
    g1_mm_ms = float(g1_full["tasks"]["murder_mysteries"]["extract_offline_ms"])
    g1_ta_ms = float(json.loads((RESULTS_DIR / "gate1_musr_team_summary.json").read_text())["extract_offline_ms"])
    g6c = json.loads((RESULTS_DIR / "gate6_prefix_kv_and_clean_novels.json").read_text())

    return {
        "m6_llama3b_op120_true_cal": {
            "dev_cal": {"correct": int(llama_dev_acc), "n": 16, "cfg": llama_op_cfg},
            "mean_extract_ms_per_q": round(float(np.mean(llama_ext_ms)), 1),
            "n": 120,
            "n_clusters": len(set(clusters_120)),
            "Qwen27B_Direct": {"correct": int(sum(a == b for a, b in zip(q27_preds, golds_120))), "accuracy": round(float(np.mean(np.array(q27_preds) == golds_120)), 4)},
            "Llama3B_Hard": {
                "correct": int(sum(a == b for a, b in zip(llama_preds_hard, golds_120))),
                "accuracy": round(float(np.mean(np.array(llama_preds_hard) == golds_120)), 4),
                **hard_stats,
                "mcnemar_vs_27b": exact_mcnemar_p(llama_preds_hard, q27_preds, golds_120),
            },
            "Llama3B_SoftBus_Def": {
                "correct": int(sum(a == b for a, b in zip(llama_preds_def, golds_120))),
                "accuracy": round(float(np.mean(np.array(llama_preds_def) == golds_120)), 4),
                **def_stats,
                "mcnemar_vs_27b": exact_mcnemar_p(llama_preds_def, q27_preds, golds_120),
            },
            "Llama3B_SoftBus_Cal_TrueDev": {
                "correct": int(sum(a == b for a, b in zip(llama_preds_cal, golds_120))),
                "accuracy": round(float(np.mean(np.array(llama_preds_cal) == golds_120)), 4),
                **cal_stats,
                "mcnemar_vs_27b": exact_mcnemar_p(llama_preds_cal, q27_preds, golds_120),
            },
        },
        "m7_provenance": {
            "qwen17b_direct_ta_n60": {"n": 60, "accuracy": round(ta_dir_60_acc, 4), "mean_ms": round(ta_dir_60_ms, 1)},
            "online_solver_ms_mean_n60": {"op": round(op_solve_ms, 3), "mm": round(mm_solve_ms, 3), "ta": round(ta_solve_ms, 3)},
            "offline_extract_units": {
                "op_ms_per_question": round(g1_op_ms_q, 1),
                "op_ms_per_4q_story": round(4.0 * g1_op_ms_q, 1),
                "op_prefix_kv_ms_per_q": round(float(g6c["prefix_kv_benchmark"]["op"]["cached_ms_per_story"]), 1),
                "mm_ms_per_story_sequential": round(g1_mm_ms, 1),
                "mm_prefix_kv_ms_per_story": round(float(g6c["prefix_kv_benchmark"]["mm"]["cached_ms_per_story"]), 1),
                "ta_ms_per_story": round(g1_ta_ms, 1),
                "ta_prefix_kv_ms_per_story": round(float(g6c["prefix_kv_benchmark"]["ta"]["cached_ms_per_story"]), 1),
            },
        },
        "gate7a_bottleneck_diagnostics": {
            "op": {
                "n_test": 240,
                "qwen17b_hard": round(op_hard_all / 240.0, 4),
                "qwen17b_soft_cal": round(op_cal_all / 240.0, 4),
                "llama3b_n60_soft_def": cb["secondary_family"]["tasks"]["op"]["soft_def"]["accuracy"],
                "llama3b_delta_pp": round(100.0 * (cb["secondary_family"]["tasks"]["op"]["soft_def"]["accuracy"] - op_cal_all / 240.0), 1),
                "tomi_clean_soft_cal": g4["tomi_zeroshot_200"]["all_200"]["soft_cal"]["accuracy"],
                "primary_bottleneck": "extraction",
            },
            "mm": {
                "n_test": 234,
                "qwen17b_hard": round(mm_hard_all / 234.0, 4),
                "qwen17b_soft_cal": round(mm_cal_all / 234.0, 4),
                "llama3b_n60_soft_def": cb["secondary_family"]["tasks"]["mm"]["soft_def"]["accuracy"],
                "llama3b_delta_pp": round(100.0 * (cb["secondary_family"]["tasks"]["mm"]["soft_def"]["accuracy"] - mm_cal_all / 234.0), 1),
                "qwen27b_direct_n60": cb["qwen27b_direct"]["mm"]["accuracy"],
                "primary_bottleneck": "graph_expressivity",
            },
            "ta": {
                "n_test": 234,
                "qwen17b_hard": round(ta_hard_all / 234.0, 4),
                "qwen17b_soft_cal": round(ta_cal_all / 234.0, 4),
                "llama3b_n60_soft_cal": cb["secondary_family"]["tasks"]["ta"]["soft_cal"]["accuracy"],
                "llama3b_delta_pp": round(100.0 * (cb["secondary_family"]["tasks"]["ta"]["soft_cal"]["accuracy"] - ta_cal_all / 234.0), 1),
                "primary_bottleneck": "mixed_extraction_and_graph",
            },
        },
    }


def main() -> None:
    if not OUT_T2.exists():
        t2 = run_m5_clean_table2()
        OUT_T2.write_text(json.dumps(t2, indent=2))
        print(f"Saved {OUT_T2}", flush=True)
    else:
        print(f"Skipping M5 (already exists: {OUT_T2})", flush=True)
    prov = run_m6_m7_and_gate7a()
    OUT_PROV.write_text(json.dumps(prov, indent=2))
    print(f"Saved {OUT_PROV}", flush=True)


if __name__ == "__main__":
    main()
