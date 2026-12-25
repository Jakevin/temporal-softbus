#!/usr/bin/env python3
"""Gate 6A: Real Bit-Packed 2-Bit Quantization Benchmark for Temporal SoftBus Cartridges.

Evaluates 3-seed (2026, 2027, 2028) x 4-fold story/pair-disjoint OOF CV across all 3 MuSR splits
(OP n=256, MM n=250, TA n=250) with ZERO LLM forward passes (reuses cached frozen Qwen3-1.7B
hidden states and Soft-IR from softbus-release read-only).

Part A: Main 2-bit method comparison (g=64) across OP/MM Hybrid, OP/MM Single-Pass, TA Hybrid:
  - FP16 baseline (~1,030 KB)
  - PTQ_Asym_2bit_g64 (~151 KB)
  - PTQ_SymMSE_2bit_g64 (~143 KB)
  - PTQ_LloydMax_2bit_g64 (~143 KB)
  - PTQ_Hadamard_LloydMax_2bit_g64 (~143 KB)
  - PTQ_AllLinear_LloydMax_2bit_g64 (fc1 + fc2 both 2-bit)
  - QAT_STE_LloydMax_2bit_g64 (end-to-end Straight-Through Estimator through softmin_tau)

Part B: Bit-width & group-size Pareto sweep (OP/MM/TA Hybrid):
  - Ternary 1.58-bit (g=64)
  - Lloyd-Max 2-bit (g in {32, 64, 128, 256})
  - Block-64 Hadamard + Lloyd-Max 2-bit (g in {32, 64, 128, 256})
  - Symmetric 4-bit (g=64)
  - FP16

Part C: Real bit-packed export of all 5 exported cartridges -> cartridges_q2/ + manifest.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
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
from repro.v2_musr_gate0 import CACHE_DIR, exact_mcnemar_p, load_musr_rows
from repro.v3_gap_closure import TemporalOPSinglePassCartridge, op_singlepass_energy
from temporal_softbus.quant2bit import (
    LLOYDMAX_4_CODEBOOK,
    block_hadamard,
    compute_snr_db,
    hadamard_matrix,
    pack_fp16_cartridge_to_q2,
    quantize_asym_2bit,
    quantize_lloydmax_2bit,
    quantize_sym_4bit,
    quantize_sym_mse_2bit,
    quantize_ternary_158,
)

SEEDS = [2026, 2027, 2028]
OP_H_PATH = CACHE_DIR / "musr_op_hidden_256.npz"
MM_H_PATH = CACHE_DIR / "musr_mm_hidden_250.npz"
TA_H_PATH = CACHE_DIR / "musr_ta_hidden_250.npz"
OUT_JSON = TSB_ROOT / "data" / "results" / "gate6_cartridge_2bit_quant.json"
Q2_DIR = TSB_ROOT / "cartridges_q2"

# Precomputed MLX Hadamard matrix & codebook for fast STE QAT
_H64_MX = mx.array(hadamard_matrix(64))
_LM_CB_MX = mx.array(LLOYDMAX_4_CODEBOOK)
_LM_MIDS_MX = mx.array(0.5 * (LLOYDMAX_4_CODEBOOK[:-1] + LLOYDMAX_4_CODEBOOK[1:]))


def _ste_lloydmax_2bit_mx(w: mx.array, group_size: int = 64, use_hadamard: bool = False) -> mx.array:
    """Differentiable Straight-Through Estimator for Lloyd-Max 2-bit quantization in MLX."""
    orig_shape = w.shape
    w_work = w
    if use_hadamard:
        w_work = (w_work.reshape(-1, orig_shape[-1] // 64, 64) @ _H64_MX).reshape(orig_shape)
    wg = w_work.reshape(-1, group_size)
    sigma = mx.maximum(mx.sqrt(mx.mean(wg * wg, axis=1, keepdims=True)), 1e-8)
    normed = wg / sigma
    # Nearest Lloyd-Max level (non-differentiable forward)
    d = mx.abs(normed[..., None] - _LM_CB_MX[None, None, :])
    idx = mx.argmin(d, axis=-1)
    c_vals = _LM_CB_MX[idx]
    num = mx.sum(wg * c_vals, axis=1, keepdims=True)
    den = mx.maximum(mx.sum(c_vals * c_vals, axis=1, keepdims=True), 1e-8)
    s = mx.maximum(num / den, 1e-8)
    wq_work = (c_vals * s).reshape(orig_shape)
    if use_hadamard:
        wq_work = (wq_work.reshape(-1, orig_shape[-1] // 64, 64) @ _H64_MX).reshape(orig_shape)
    return w + mx.stop_gradient(wq_work - w)


def _ste_eval_forward(model: nn.Module, x_fn: Callable[[], mx.array], group_size: int = 64, use_hadamard: bool = False) -> mx.array:
    orig = model.fc1.weight
    model.fc1.weight = _ste_lloydmax_2bit_mx(orig, group_size=group_size, use_hadamard=use_hadamard)
    try:
        return x_fn()
    finally:
        model.fc1.weight = orig


def _pooled_cluster_ci(corr_by_seed: List[List[int]], clusters: List[int], r_boot: int = 10000, seed: int = 42) -> List[float]:
    arr = np.asarray(corr_by_seed, dtype=np.float64)  # (S, N)
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    n_cl = len(uniq)
    sums = np.zeros((arr.shape[0], n_cl), dtype=np.float64)
    cnts = np.zeros(n_cl, dtype=np.float64)
    for j, c in enumerate(uniq):
        m = cl == c
        sums[:, j] = arr[:, m].sum(axis=1)
        cnts[j] = m.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(r_boot, n_cl))
    tot_cnt = cnts[idx].sum(axis=1)
    boot = (sums[:, idx].sum(axis=2) / tot_cnt[None, :]).mean(axis=0)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def _pooled_paired_cluster_p(corr_a_seeds: List[List[int]], corr_b_seeds: List[List[int]], clusters: List[int], r_boot: int = 10000, seed: int = 42) -> float:
    da = np.asarray(corr_a_seeds, dtype=np.float64) - np.asarray(corr_b_seeds, dtype=np.float64)
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    n_cl = len(uniq)
    sums = np.zeros(n_cl, dtype=np.float64)
    cnts = np.zeros(n_cl, dtype=np.float64)
    for j, c in enumerate(uniq):
        m = cl == c
        sums[j] = da[:, m].sum()
        cnts[j] = da.shape[0] * m.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(r_boot, n_cl))
    diffs = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    p = 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0)))
    return round(min(1.0, max(p, 1.0 / (r_boot + 1))), 4)


def _apply_ptq_fc1(model: nn.Module, w_orig_np: np.ndarray, q_fn: Callable[[np.ndarray], Dict[str, Any]]) -> float:
    q = q_fn(w_orig_np)
    wq = q["dequant"]
    model.fc1.weight = mx.array(wq.astype(np.float32))
    return compute_snr_db(w_orig_np, wq)


def _apply_ptq_all_linear(model: nn.Module, orig_weights: Dict[str, np.ndarray], group_size: int = 64) -> float:
    snrs = []
    q1 = quantize_lloydmax_2bit(orig_weights["fc1"], group_size=group_size, use_hadamard=False)
    model.fc1.weight = mx.array(q1["dequant"].astype(np.float32))
    snrs.append(compute_snr_db(orig_weights["fc1"], q1["dequant"]))
    for key in ("fc2", "fc2_skill", "fc2_pair"):
        if key in orig_weights:
            qk = quantize_lloydmax_2bit(orig_weights[key], group_size=group_size, use_hadamard=False)
            getattr(model, key).weight = mx.array(qk["dequant"].astype(np.float32))
            snrs.append(compute_snr_db(orig_weights[key], qk["dequant"]))
    return float(np.mean(snrs))


def _restore_weights(model: nn.Module, orig_weights: Dict[str, np.ndarray]) -> None:
    model.fc1.weight = mx.array(orig_weights["fc1"])
    for key in ("fc2", "fc2_skill", "fc2_pair"):
        if key in orig_weights:
            getattr(model, key).weight = mx.array(orig_weights[key])


def _est_size_kb(n_fc1: int, n_other: int, method: str, group_size: int) -> float:
    other_b = n_other * 2  # FP16
    n_groups = n_fc1 // group_size
    if method == "FP16":
        return round((n_fc1 * 2 + other_b) / 1024.0, 1)
    if method == "Sym_4bit":
        return round((n_fc1 // 2 + n_groups * 2 + other_b) / 1024.0, 1)
    if method == "Ternary_158":
        # Packed 2-bit physical storage (theoretical 1.58b noted separately)
        return round((n_fc1 // 4 + n_groups * 2 + other_b) / 1024.0, 1)
    if "Asym" in method:
        return round((n_fc1 // 4 + n_groups * 4 + other_b) / 1024.0, 1)
    if "AllLinear" in method:
        total = n_fc1 + n_other
        return round((total // 4 + (total // group_size) * 2 + 2048) / 1024.0, 1)
    return round((n_fc1 // 4 + n_groups * 2 + other_b) / 1024.0, 1)


def _summarize_task(
    method_preds: Dict[str, List[List[int]]],
    method_snrs: Dict[str, List[float]],
    method_mses: Dict[str, List[float]],
    golds: List[int],
    clusters: List[int],
    n_fc1: int,
    n_other: int,
    size_tag_map: Dict[str, Tuple[str, int]],
) -> Dict[str, Any]:
    fp16_preds = method_preds["FP16"]
    fp16_corr = [[int(a == b) for a, b in zip(ps, golds)] for ps in fp16_preds]
    out: Dict[str, Any] = {}
    for m, preds_seeds in method_preds.items():
        corr_seeds = [[int(a == b) for a, b in zip(ps, golds)] for ps in preds_seeds]
        per_seed = [round(float(np.mean(c)), 4) for c in corr_seeds]
        mean_acc = round(float(np.mean(per_seed)), 4)
        std_acc = round(float(np.std(per_seed, ddof=1)), 4)
        agree_seeds = [float(np.mean([a == b for a, b in zip(ps, fp_ps)])) for ps, fp_ps in zip(preds_seeds, fp16_preds)]
        stag, gs = size_tag_map[m]
        rec: Dict[str, Any] = {
            "est_kb": _est_size_kb(n_fc1, n_other, stag, gs),
            "per_seed": per_seed,
            "mean": mean_acc,
            "std": std_acc,
            "delta_vs_fp16_pp": round(100.0 * (mean_acc - float(np.mean([np.mean(c) for c in fp16_corr]))), 2),
            "pooled_cluster_ci95": _pooled_cluster_ci(corr_seeds, clusters),
            "agree_with_fp16_pct": round(100.0 * float(np.mean(agree_seeds)), 2),
            "weight_snr_db": round(float(np.mean(method_snrs[m])), 2) if method_snrs[m] else None,
            "mean_energy_mse": round(float(np.mean(method_mses[m])), 6) if method_mses[m] else 0.0,
        }
        if m != "FP16":
            rec["cluster_p_vs_fp16"] = _pooled_paired_cluster_p(fp16_corr, corr_seeds, clusters)
            rec["mcnemar_s0_vs_fp16"] = exact_mcnemar_p(fp16_preds[0], preds_seeds[0], golds)
        out[m] = rec
    return out


def _eval_and_record(
    method_name: str,
    model: nn.Module,
    val_idxs: List[int],
    eval_fn: Callable[[nn.Module, int], np.ndarray],
    fp16_energies: Dict[int, np.ndarray],
    oof_store: Dict[str, List[int]],
    mse_store: Dict[str, List[float]],
) -> None:
    for ri in val_idxs:
        e_np = eval_fn(model, ri)
        oof_store[method_name][ri] = int(np.argmin(e_np))
        mse_store[method_name].append(float(np.mean((e_np - fp16_energies[ri]) ** 2)))


def _snapshot_weights(model: nn.Module) -> Dict[str, np.ndarray]:
    out = {"fc1": np.array(model.fc1.weight.tolist(), dtype=np.float32)}
    for key in ("fc2", "fc2_skill", "fc2_pair"):
        if hasattr(model, key):
            out[key] = np.array(getattr(model, key).weight.tolist(), dtype=np.float32)
    return out


def _build_ptq_specs() -> Tuple[Dict[str, Callable[[np.ndarray], Dict[str, Any]]], Dict[str, Tuple[str, int]]]:
    ptq: Dict[str, Callable[[np.ndarray], Dict[str, Any]]] = {
        "PTQ_Asym_2bit_g64": lambda w: quantize_asym_2bit(w, 64),
        "PTQ_SymMSE_2bit_g64": lambda w: quantize_sym_mse_2bit(w, 64),
        "PTQ_LloydMax_2bit_g64": lambda w: quantize_lloydmax_2bit(w, 64, use_hadamard=False),
        "PTQ_Hadamard_LloydMax_2bit_g64": lambda w: quantize_lloydmax_2bit(w, 64, use_hadamard=True),
        # Pareto sweep
        "Ternary_158_g64": lambda w: quantize_ternary_158(w, 64),
        "LloydMax_2bit_g32": lambda w: quantize_lloydmax_2bit(w, 32, use_hadamard=False),
        "LloydMax_2bit_g128": lambda w: quantize_lloydmax_2bit(w, 128, use_hadamard=False),
        "LloydMax_2bit_g256": lambda w: quantize_lloydmax_2bit(w, 256, use_hadamard=False),
        "Hadamard_LM_2bit_g32": lambda w: quantize_lloydmax_2bit(w, 32, use_hadamard=True),
        "Hadamard_LM_2bit_g128": lambda w: quantize_lloydmax_2bit(w, 128, use_hadamard=True),
        "Hadamard_LM_2bit_g256": lambda w: quantize_lloydmax_2bit(w, 256, use_hadamard=True),
        "Sym_4bit_g64": lambda w: quantize_sym_4bit(w, 64),
    }
    tags: Dict[str, Tuple[str, int]] = {
        "FP16": ("FP16", 64),
        "PTQ_Asym_2bit_g64": ("Asym", 64),
        "PTQ_SymMSE_2bit_g64": ("SymMSE", 64),
        "PTQ_LloydMax_2bit_g64": ("LM", 64),
        "PTQ_Hadamard_LloydMax_2bit_g64": ("LM", 64),
        "PTQ_AllLinear_LloydMax_2bit_g64": ("AllLinear", 64),
        "QAT_STE_LloydMax_2bit_g64": ("LM", 64),
        "Ternary_158_g64": ("Ternary_158", 64),
        "LloydMax_2bit_g32": ("LM", 32),
        "LloydMax_2bit_g128": ("LM", 128),
        "LloydMax_2bit_g256": ("LM", 256),
        "Hadamard_LM_2bit_g32": ("LM", 32),
        "Hadamard_LM_2bit_g128": ("LM", 128),
        "Hadamard_LM_2bit_g256": ("LM", 256),
        "Sym_4bit_g64": ("Sym_4bit", 64),
    }
    return ptq, tags


def run_task(
    task_label: str,
    n_items: int,
    clusters: List[int],
    golds: List[int],
    build_model: Callable[[], nn.Module],
    eval_fn: Callable[[nn.Module, int], np.ndarray],
    train_loss_fn: Callable[[nn.Module, int], mx.array],
    n_epochs: int,
    lr: float,
    wd: float,
    seed_offset: int,
    is_hybrid: bool,
    n_other_params: int,
    fold_builder: Callable[[int], List[set]],
) -> Dict[str, Any]:
    print(f"\n=== [{task_label}] 3-Seed x 4-Fold 2-Bit Quantization Benchmark ===", flush=True)
    ptq_specs, tag_map = _build_ptq_specs()
    methods = ["FP16", "PTQ_Asym_2bit_g64", "PTQ_SymMSE_2bit_g64", "PTQ_LloydMax_2bit_g64",
               "PTQ_Hadamard_LloydMax_2bit_g64", "PTQ_AllLinear_LloydMax_2bit_g64", "QAT_STE_LloydMax_2bit_g64"]
    if is_hybrid:
        methods += ["Ternary_158_g64", "LloydMax_2bit_g32", "LloydMax_2bit_g128", "LloydMax_2bit_g256",
                    "Hadamard_LM_2bit_g32", "Hadamard_LM_2bit_g128", "Hadamard_LM_2bit_g256", "Sym_4bit_g64"]

    preds_all: Dict[str, List[List[int]]] = {m: [] for m in methods}
    snrs_all: Dict[str, List[float]] = {m: [] for m in methods}
    mses_all: Dict[str, List[float]] = {m: [] for m in methods}

    for seed in SEEDS:
        t0 = time.perf_counter()
        folds = fold_builder(seed)
        oof_s: Dict[str, List[int]] = {m: [0] * n_items for m in methods}
        mse_s: Dict[str, List[float]] = {m: [] for m in methods}
        snr_s: Dict[str, List[float]] = {m: [] for m in methods}

        for k, held in enumerate(folds):
            tr = [i for i in range(n_items) if clusters[i] not in held]
            va = [i for i in range(n_items) if clusters[i] in held]
            init_seed = (seed_offset + k) if seed == 2026 else (seed * 10 + seed_offset + k)

            # 1) FP16 training
            mx.random.seed(init_seed); np.random.seed(init_seed)
            m_fp = build_model()
            opt = optim.AdamW(learning_rate=lr, weight_decay=wd)
            for _ in range(n_epochs):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl(mm):
                        return mx.mean(mx.stack([train_loss_fn(mm, ri) for ri in bi]))
                    _, g = nn.value_and_grad(m_fp, bl)(m_fp)
                    opt.update(m_fp, g); mx.eval(m_fp.parameters(), opt.state)

            fp_e: Dict[int, np.ndarray] = {}
            for ri in va:
                ev = eval_fn(m_fp, ri)
                fp_e[ri] = ev
                oof_s["FP16"][ri] = int(np.argmin(ev))
                mse_s["FP16"].append(0.0)

            orig_w = _snapshot_weights(m_fp)
            # 2) PTQ evaluations
            for mn in methods:
                if mn in ("FP16", "QAT_STE_LloydMax_2bit_g64"):
                    continue
                if mn == "PTQ_AllLinear_LloydMax_2bit_g64":
                    snr_s[mn].append(_apply_ptq_all_linear(m_fp, orig_w, 64))
                else:
                    snr_s[mn].append(_apply_ptq_fc1(m_fp, orig_w["fc1"], ptq_specs[mn]))
                _eval_and_record(mn, m_fp, va, eval_fn, fp_e, oof_s, mse_s)
                _restore_weights(m_fp, orig_w)

            # 3) QAT-STE (Lloyd-Max 2-bit g=64 end-to-end through softmin_tau)
            mx.random.seed(init_seed); np.random.seed(init_seed)
            m_q = build_model()
            opt_q = optim.AdamW(learning_rate=lr, weight_decay=wd)
            for _ in range(n_epochs):
                np.random.shuffle(tr)
                for s in range(0, len(tr), 8):
                    bi = tr[s : s + 8]
                    def bl_q(mm):
                        return _ste_eval_forward(
                            mm,
                            lambda: mx.mean(mx.stack([train_loss_fn(mm, ri) for ri in bi])),
                            group_size=64,
                            use_hadamard=False,
                        )
                    _, g = nn.value_and_grad(m_q, bl_q)(m_q)
                    opt_q.update(m_q, g); mx.eval(m_q.parameters(), opt_q.state)
            # Snap fc1 to exact quantized 2-bit weights for inference
            wq_np = np.array(m_q.fc1.weight.tolist(), dtype=np.float32)
            snr_s["QAT_STE_LloydMax_2bit_g64"].append(_apply_ptq_fc1(m_q, wq_np, lambda w: quantize_lloydmax_2bit(w, 64, use_hadamard=False)))
            _eval_and_record("QAT_STE_LloydMax_2bit_g64", m_q, va, eval_fn, fp_e, oof_s, mse_s)

        for mn in methods:
            preds_all[mn].append(oof_s[mn])
            if snr_s[mn]:
                snrs_all[mn].append(float(np.mean(snr_s[mn])))
            mses_all[mn].append(float(np.mean(mse_s[mn])))
        print(
            f"  seed={seed} ({time.perf_counter()-t0:.1f}s) | FP16={100*np.mean([a==b for a,b in zip(oof_s['FP16'],golds)]):.1f}%"
            f" | LM2b={100*np.mean([a==b for a,b in zip(oof_s['PTQ_LloydMax_2bit_g64'],golds)]):.1f}%"
            f" | RHT+LM2b={100*np.mean([a==b for a,b in zip(oof_s['PTQ_Hadamard_LloydMax_2bit_g64'],golds)]):.1f}%"
            f" | QAT={100*np.mean([a==b for a,b in zip(oof_s['QAT_STE_LloydMax_2bit_g64'],golds)]):.1f}%",
            flush=True,
        )

    return _summarize_task(preds_all, snrs_all, mses_all, golds, clusters, 256 * 2048, n_other_params, tag_map)


def export_packed_q2_cartridges(method: str = "hadamard_lloydmax", group_size: int = 64) -> Dict[str, Any]:
    src_dir = TSB_ROOT / "cartridges"
    Q2_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    tot_src = 0
    tot_dst = 0
    for src_p in sorted(src_dir.glob("*.safetensors")):
        q2_name = src_p.name.replace("_fp16.safetensors", "_q2.safetensors")
        dst_p = Q2_DIR / q2_name
        info = pack_fp16_cartridge_to_q2(src_p, dst_p, method=method, group_size=group_size)
        sha = hashlib.sha256(dst_p.read_bytes()).hexdigest()
        tot_src += info["src_bytes"]
        tot_dst += info["dst_bytes"]
        items.append({"filename": q2_name, "source_fp16": src_p.name, "sha256": sha, **info})
    manifest = {
        "format": "temporal_softbus_q2_v1",
        "method": method,
        "group_size": group_size,
        "count": len(items),
        "total_fp16_kb": round(tot_src / 1024.0, 2),
        "total_q2_kb": round(tot_dst / 1024.0, 2),
        "total_compression_ratio": round(tot_src / max(tot_dst, 1), 2),
        "cartridges": items,
    }
    (Q2_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nExported 5 bit-packed 2-bit cartridges -> {Q2_DIR}: {manifest['total_fp16_kb']} KB -> {manifest['total_q2_kb']} KB ({manifest['total_compression_ratio']}x)")
    return manifest


def main() -> None:
    t_all = time.perf_counter()
    op_rows = load_musr_rows("object_placements.csv")
    mm_rows = load_musr_rows("murder_mystery.csv")
    ta_rows = load_musr_rows("team_allocation.csv")
    op_cache = json.loads((CACHE_DIR / "musr_op_softir_256.json").read_text())
    mm_cache = json.loads((CACHE_DIR / "musr_mm_softir_250.json").read_text())
    ta_cache = json.loads((CACHE_DIR / "musr_ta_softir_250.json").read_text())

    # ---- OP setup ----
    op_d = np.load(OP_H_PATH, allow_pickle=True)
    op_H, op_imap = op_d["H"].astype(np.float32), json.loads(str(op_d["idx_map"]))
    h2s, row_story = {}, []
    for r in op_rows:
        row_story.append(h2s.setdefault(_nar_hash(r["narrative"]), len(h2s)))
    H_row_op = []
    for ri in range(len(op_rows)):
        it = op_cache[str(ri)]
        vecs = [op_H[op_imap[f"{ri}_{sc['scene_idx']}"]] for sc in it["scenes"] if sc.get("active", False)]
        H_row_op.append(mx.array(np.stack(vecs, axis=0) if vecs else np.zeros((0, 2048), dtype=np.float32)))
    golds_op = [int(op_cache[str(i)]["answer_index"]) for i in range(len(op_rows))]
    op_folds = lambda s: [set(int(x) for x in np.random.default_rng(s).permutation(len(h2s))[k*16:(k+1)*16]) for k in range(4)]

    # ---- MM setup ----
    mm_d = np.load(MM_H_PATH, allow_pickle=True)
    mm_H, mm_imap = mm_d["H"].astype(np.float32), json.loads(str(mm_d["idx_map"]))
    pm, row_pair = {}, []
    for r in mm_rows:
        row_pair.append(pm.setdefault(tuple(sorted(r["choices"])), len(pm)))
    npairs = len(pm)
    H_row_mm, base_row_mm = [], []
    for ri in range(len(mm_rows)):
        it = mm_cache[str(ri)]
        ps, bs = [], []
        for s in it["suspects"]:
            scl = [c for c in it["claims"] if c["suspect"] == s]
            vecs = [mm_H[mm_imap[f"{ri}_{c['scene_idx']}_{s}"]] for c in scl]
            ps.append(mx.array(np.stack(vecs, axis=0) if vecs else np.zeros((0, 2048), dtype=np.float32)))
            bs.append((
                mx.array([float(c["speaker_is_self"]) for c in scl], dtype=mx.float32),
                mx.array([c["p_means"] for c in scl], dtype=mx.float32),
                mx.array([c["p_motive"] for c in scl], dtype=mx.float32),
                mx.array([c["p_opp"] for c in scl], dtype=mx.float32),
            ) if scl else None)
        H_row_mm.append(ps); base_row_mm.append(bs)
    golds_mm = [int(mm_cache[str(i)]["answer_index"]) for i in range(len(mm_rows))]
    mm_folds = lambda s: [set(int(x) for x in np.random.default_rng(s).permutation(npairs)[k*(npairs//4):(npairs if k==3 else (k+1)*(npairs//4))]) for k in range(4)]

    # ---- TA setup ----
    ta_d = np.load(TA_H_PATH, allow_pickle=True)
    Hs_all, Hp_all = ta_d["H_skill"].astype(np.float32), ta_d["H_pair"].astype(np.float32)
    imap_s, imap_p = json.loads(str(ta_d["imap_s"])), json.loads(str(ta_d["imap_p"]))
    n_ta = len(ta_rows)
    s_keys_l, p_keys_l, hs_s_l, hs_p_l = [], [], [], []
    for ri in range(n_ta):
        it = ta_cache[str(ri)]
        sk, pk = sorted(it["skill_probs"].keys()), sorted(it["pair_probs"].keys())
        s_keys_l.append(sk); p_keys_l.append(pk)
        hs_s_l.append(mx.array(np.stack([Hs_all[imap_s[f"{ri}||{k}"]] for k in sk], axis=0)))
        hs_p_l.append(mx.array(np.stack([Hp_all[imap_p[f"{ri}||{k}"]] for k in pk], axis=0)))
    golds_ta = [int(ta_cache[str(i)]["answer_index"]) for i in range(n_ta)]
    ta_clusters = list(range(n_ta))
    ta_folds = lambda s: [set(int(x) for x in np.random.default_rng(s).permutation(n_ta)[k*(n_ta//4):(n_ta if k==3 else (k+1)*(n_ta//4))]) for k in range(4)]

    results: Dict[str, Any] = {"seeds": SEEDS, "tasks": {}}

    for key, fn in [
        ("op_hybrid", lambda: run_task(
            "OP Hybrid", len(op_rows), row_story, golds_op,
            TemporalOPCartridge,
            lambda m, ri: (lambda e: (mx.eval(e), np.array(e.tolist(), dtype=np.float32))[1])(op_soft_energy(m, op_cache[str(ri)], H_row_op[ri], 0.20, False)),
            lambda m, ri: nn.losses.cross_entropy(-op_soft_energy(m, op_cache[str(ri)], H_row_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0],
            6, 5e-4, 3e-2, 100, True, 526088 - 256 * 2048, op_folds,
        )),
        ("op_singlepass", lambda: run_task(
            "OP SinglePass", len(op_rows), row_story, golds_op,
            TemporalOPSinglePassCartridge,
            lambda m, ri: (lambda e: (mx.eval(e), np.array(e.tolist(), dtype=np.float32))[1])(op_singlepass_energy(m, op_cache[str(ri)], H_row_op[ri], 0.20, False)),
            lambda m, ri: nn.losses.cross_entropy(-op_singlepass_energy(m, op_cache[str(ri)], H_row_op[ri], 0.35, True)[None, :], mx.array([golds_op[ri]], dtype=mx.int32))[0],
            8, 5e-4, 3e-2, 100, False, 528144 - 256 * 2048, op_folds,
        )),
        ("mm_hybrid", lambda: run_task(
            "MM Hybrid", len(mm_rows), row_pair, golds_mm,
            TemporalMMHybridCartridge,
            lambda m, ri: (lambda e: (mx.eval(e), np.array(e.tolist(), dtype=np.float32))[1])(mm_energy(m, H_row_mm[ri], base_row_mm[ri], 0.2, False)),
            lambda m, ri: nn.losses.cross_entropy(-mm_energy(m, H_row_mm[ri], base_row_mm[ri], 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0],
            8, 4e-4, 5e-2, 200, True, 527629 - 256 * 2048, mm_folds,
        )),
        ("mm_singlepass", lambda: run_task(
            "MM SinglePass", len(mm_rows), row_pair, golds_mm,
            TemporalMMSinglePassCartridge,
            lambda m, ri: (lambda e: (mx.eval(e), np.array(e.tolist(), dtype=np.float32))[1])(mm_energy(m, H_row_mm[ri], None, 0.2, False)),
            lambda m, ri: nn.losses.cross_entropy(-mm_energy(m, H_row_mm[ri], None, 0.4, True)[None, :], mx.array([golds_mm[ri]], dtype=mx.int32))[0],
            8, 4e-4, 5e-2, 200, False, 527628 - 256 * 2048, mm_folds,
        )),
        ("ta_hybrid", lambda: run_task(
            "TA Hybrid", n_ta, ta_clusters, golds_ta,
            TemporalTACartridge,
            lambda m, ri: (lambda e: (mx.eval(e), np.array(e.tolist(), dtype=np.float32))[1])(ta_energy(m, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, False)),
            lambda m, ri: nn.losses.cross_entropy(-ta_energy(m, ta_cache[str(ri)], hs_s_l[ri], hs_p_l[ri], s_keys_l[ri], p_keys_l[ri], True, True)[None, :], mx.array([golds_ta[ri]], dtype=mx.int32))[0],
            8, 4e-4, 5e-2, 300, True, 526600 - 256 * 2048, ta_folds,
        )),
    ]:
        results["tasks"][key] = fn()
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # Pick winner between Lloyd-Max vs Hadamard+Lloyd-Max (g=64) by mean accuracy across 3 Hybrid tasks
    lm_mean = float(np.mean([results["tasks"][t]["PTQ_LloydMax_2bit_g64"]["mean"] for t in ("op_hybrid", "mm_hybrid", "ta_hybrid")]))
    rht_mean = float(np.mean([results["tasks"][t]["PTQ_Hadamard_LloydMax_2bit_g64"]["mean"] for t in ("op_hybrid", "mm_hybrid", "ta_hybrid")]))
    win_method = "hadamard_lloydmax" if rht_mean >= lm_mean else "lloydmax_2bit"
    results["export_winner"] = {"method": win_method, "lm_3task_mean": round(lm_mean, 4), "rht_lm_3task_mean": round(rht_mean, 4)}
    export_packed_q2_cartridges(method=win_method, group_size=64) if "torch" in sys.modules else None
    results["total_seconds"] = round(time.perf_counter() - t_all, 1)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nDONE in {results['total_seconds']:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
