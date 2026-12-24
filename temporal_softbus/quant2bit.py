"""Real bit-packed 2-bit quantization & Block-Hadamard (RHT) module for Temporal SoftBus.

Pure NumPy + PyTorch (zero MLX dependency). Packs 4 x 2-bit codes per uint8 byte so
~1.03 MB FP16 compatibility cartridges shrink to ~143 KB on disk (~7.2x compression)
while keeping tiny (< 8 KB) biases, LayerNorm, fc2 readout, and scalar energy weights in FP16.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple, Type

import numpy as np
from safetensors import safe_open

# Optimal 4-level Gaussian Lloyd-Max codebook for N(0, 1)
LLOYDMAX_4_CODEBOOK = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
SYM_4_CODEBOOK = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)


def hadamard_matrix(n: int) -> np.ndarray:
    """Return exact normalized symmetric orthogonal Sylvester Hadamard matrix H_n / sqrt(n)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    return h / math.sqrt(float(n))


def block_hadamard(w: np.ndarray, block_size: int = 64) -> np.ndarray:
    """Apply symmetric orthogonal block Walsh-Hadamard transform along last axis.

    Because H_b is symmetric and orthogonal (H_b^T = H_b, H_b^2 = I_b), this function
    is its own exact inverse with zero stored rotation parameters.
    """
    arr = np.asarray(w, dtype=np.float32)
    in_dim = arr.shape[-1]
    if in_dim % block_size != 0:
        raise ValueError(f"Last dim {in_dim} must be divisible by block_size={block_size}")
    h = hadamard_matrix(block_size)
    orig_shape = arr.shape
    blk = arr.reshape(-1, in_dim // block_size, block_size)
    rot = blk @ h
    return rot.reshape(orig_shape).astype(np.float32)


def _group_view(w: np.ndarray, group_size: int) -> Tuple[np.ndarray, Tuple[int, ...]]:
    arr = np.asarray(w, dtype=np.float32)
    if arr.shape[-1] % group_size != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} must be divisible by group_size={group_size}")
    return arr.reshape(-1, group_size), arr.shape


def quantize_asym_2bit(w: np.ndarray, group_size: int = 64) -> Dict[str, Any]:
    """Uniform asymmetric affine 2-bit RTN quantization (codes in {0,1,2,3}, FP16 scale & zero)."""
    wg, orig_shape = _group_view(w, group_size)
    w_min = wg.min(axis=1, keepdims=True)
    w_max = wg.max(axis=1, keepdims=True)
    scales = np.maximum((w_max - w_min) / 3.0, 1e-8).astype(np.float16).astype(np.float32)
    zeros = w_min.astype(np.float16).astype(np.float32)
    codes = np.clip(np.rint((wg - zeros) / scales), 0, 3).astype(np.uint8)
    wq = (codes.astype(np.float32) * scales + zeros).reshape(orig_shape)
    return {
        "codes": codes.reshape(orig_shape),
        "scales": scales.reshape(orig_shape[0], -1).astype(np.float16),
        "zeros": zeros.reshape(orig_shape[0], -1).astype(np.float16),
        "dequant": wq,
        "use_hadamard": False,
        "group_size": int(group_size),
        "method": "asym_2bit",
    }


def quantize_sym_mse_2bit(w: np.ndarray, group_size: int = 64, n_grid: int = 21) -> Dict[str, Any]:
    """Grid-searched MSE-optimal symmetric 4-level 2-bit quantization [-1.5,-0.5,+0.5,+1.5]*s."""
    wg, orig_shape = _group_view(w, group_size)
    amax = np.maximum(np.max(np.abs(wg), axis=1, keepdims=True), 1e-8)
    best_s = amax / 1.5
    best_mse = np.full((wg.shape[0], 1), np.inf, dtype=np.float32)
    best_codes = np.zeros_like(wg, dtype=np.uint8)

    for alpha in np.linspace(0.55, 1.15, n_grid, dtype=np.float32):
        s = np.maximum((amax * alpha) / 1.5, 1e-8)
        idx = np.clip(np.rint(wg / s + 1.5), 0, 3).astype(np.uint8)
        rec = SYM_4_CODEBOOK[idx] * s
        mse = np.mean((wg - rec) ** 2, axis=1, keepdims=True)
        better = mse < best_mse
        best_mse = np.where(better, mse, best_mse)
        best_s = np.where(better, s, best_s)
        best_codes = np.where(better, idx, best_codes)

    scales_fp16 = best_s.astype(np.float16)
    scales_f32 = scales_fp16.astype(np.float32)
    wq = (SYM_4_CODEBOOK[best_codes] * scales_f32).reshape(orig_shape)
    return {
        "codes": best_codes.reshape(orig_shape),
        "scales": scales_fp16.reshape(orig_shape[0], -1),
        "codebook": SYM_4_CODEBOOK.copy(),
        "dequant": wq,
        "use_hadamard": False,
        "group_size": int(group_size),
        "method": "sym_mse_2bit",
    }


def quantize_lloydmax_2bit(
    w: np.ndarray,
    group_size: int = 64,
    use_hadamard: bool = False,
    refine_scale: bool = True,
    hadamard_block: int = 64,
) -> Dict[str, Any]:
    """Gaussian Lloyd-Max 2-bit quantization (optional Block-Hadamard RHT + closed-form scale refinement)."""
    w_work = block_hadamard(w, hadamard_block) if use_hadamard else np.asarray(w, dtype=np.float32)
    wg, orig_shape = _group_view(w_work, group_size)
    sigma = np.maximum(np.sqrt(np.mean(wg * wg, axis=1, keepdims=True)), 1e-8)
    mids = 0.5 * (LLOYDMAX_4_CODEBOOK[:-1] + LLOYDMAX_4_CODEBOOK[1:])

    normed = wg / sigma
    codes = np.digitize(normed, mids).astype(np.uint8)
    c_vals = LLOYDMAX_4_CODEBOOK[codes]

    if refine_scale:
        num = np.sum(wg * c_vals, axis=1, keepdims=True)
        den = np.maximum(np.sum(c_vals * c_vals, axis=1, keepdims=True), 1e-8)
        s = np.maximum(num / den, 1e-8)
        # Re-assign once against refined scale for exact nearest-level optimality
        codes = np.digitize(wg / s, mids).astype(np.uint8)
        c_vals = LLOYDMAX_4_CODEBOOK[codes]
        num = np.sum(wg * c_vals, axis=1, keepdims=True)
        den = np.maximum(np.sum(c_vals * c_vals, axis=1, keepdims=True), 1e-8)
        s = np.maximum(num / den, 1e-8)
    else:
        s = sigma

    scales_fp16 = s.astype(np.float16)
    scales_f32 = scales_fp16.astype(np.float32)
    wq_work = (LLOYDMAX_4_CODEBOOK[codes] * scales_f32).reshape(orig_shape)
    wq = block_hadamard(wq_work, hadamard_block) if use_hadamard else wq_work
    return {
        "codes": codes.reshape(orig_shape),
        "scales": scales_fp16.reshape(orig_shape[0], -1),
        "codebook": LLOYDMAX_4_CODEBOOK.copy(),
        "dequant": wq.astype(np.float32),
        "use_hadamard": bool(use_hadamard),
        "hadamard_block": int(hadamard_block),
        "group_size": int(group_size),
        "method": "hadamard_lloydmax_2bit" if use_hadamard else "lloydmax_2bit",
    }


def quantize_ternary_158(w: np.ndarray, group_size: int = 64) -> Dict[str, Any]:
    """1.58-bit ternary {-1, 0, +1} * s_g with threshold 0.7 * mean(|w_g|) and optimal scale."""
    wg, orig_shape = _group_view(w, group_size)
    thr = 0.7 * np.mean(np.abs(wg), axis=1, keepdims=True)
    tern = np.where(wg > thr, 1.0, np.where(wg < -thr, -1.0, 0.0)).astype(np.float32)
    den = np.maximum(np.sum(tern * tern, axis=1, keepdims=True), 1.0)
    s = np.maximum(np.sum(wg * tern, axis=1, keepdims=True) / den, 1e-8)
    scales_fp16 = s.astype(np.float16)
    wq = (tern * scales_fp16.astype(np.float32)).reshape(orig_shape)
    codes = (tern + 1.0).astype(np.uint8).reshape(orig_shape)  # {0, 1, 2}
    return {
        "codes": codes,
        "scales": scales_fp16.reshape(orig_shape[0], -1),
        "dequant": wq.astype(np.float32),
        "group_size": int(group_size),
        "method": "ternary_158",
    }


def quantize_sym_4bit(w: np.ndarray, group_size: int = 64) -> Dict[str, Any]:
    """Symmetric 4-bit RTN quantization (15 levels in [-7, +7] * s_g)."""
    wg, orig_shape = _group_view(w, group_size)
    amax = np.maximum(np.max(np.abs(wg), axis=1, keepdims=True), 1e-8)
    s = (amax / 7.0).astype(np.float16).astype(np.float32)
    q = np.clip(np.rint(wg / s), -7, 7)
    wq = (q * s).reshape(orig_shape)
    return {
        "codes": (q + 7).astype(np.uint8).reshape(orig_shape),
        "scales": s.reshape(orig_shape[0], -1).astype(np.float16),
        "dequant": wq.astype(np.float32),
        "group_size": int(group_size),
        "method": "sym_4bit",
    }


def pack_2bit(codes_u8: np.ndarray) -> np.ndarray:
    """Bit-pack 4 consecutive 2-bit codes in {0,1,2,3} into 1 uint8 byte."""
    arr = np.asarray(codes_u8, dtype=np.uint8)
    if arr.shape[-1] % 4 != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} must be divisible by 4")
    if np.any(arr > 3):
        raise ValueError("All 2-bit codes must be in {0, 1, 2, 3}")
    c = arr.reshape(*arr.shape[:-1], arr.shape[-1] // 4, 4)
    packed = c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)
    return packed.astype(np.uint8)


def unpack_2bit(packed_u8: np.ndarray) -> np.ndarray:
    """Unpack uint8 array back to 2-bit codes in {0, 1, 2, 3} (exact inverse of pack_2bit)."""
    arr = np.asarray(packed_u8, dtype=np.uint8)
    c0 = arr & 0x03
    c1 = (arr >> 2) & 0x03
    c2 = (arr >> 4) & 0x03
    c3 = (arr >> 6) & 0x03
    stacked = np.stack([c0, c1, c2, c3], axis=-1)
    return stacked.reshape(*arr.shape[:-1], arr.shape[-1] * 4).astype(np.uint8)


def compute_snr_db(orig: np.ndarray, approx: np.ndarray) -> float:
    o = np.asarray(orig, dtype=np.float64)
    err = o - np.asarray(approx, dtype=np.float64)
    sig_pow = float(np.mean(o * o))
    err_pow = float(np.mean(err * err))
    if err_pow <= 1e-18:
        return 99.0
    return float(10.0 * math.log10(max(sig_pow, 1e-18) / err_pow))


def pack_fp16_cartridge_to_q2(
    src_path: str | Path,
    dst_path: str | Path,
    method: str = "hadamard_lloydmax",
    group_size: int = 64,
    hadamard_block: int = 64,
) -> Dict[str, Any]:
    """Convert an exported FP16 .safetensors cartridge to a real bit-packed 2-bit file."""
    import torch
    from safetensors.torch import save_file

    src_p = Path(src_path)
    dst_p = Path(dst_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    raw_np: Dict[str, np.ndarray] = {}
    with safe_open(str(src_p), framework="numpy") as f:
        for k in f.keys():
            raw_np[k] = f.get_tensor(k)

    w = raw_np["fc1.weight"].astype(np.float32)
    if method == "asym_2bit":
        q = quantize_asym_2bit(w, group_size=group_size)
    elif method == "sym_mse_2bit":
        q = quantize_sym_mse_2bit(w, group_size=group_size)
    elif method == "lloydmax_2bit":
        q = quantize_lloydmax_2bit(w, group_size=group_size, use_hadamard=False, hadamard_block=hadamard_block)
    elif method in ("hadamard_lloydmax", "hadamard_lloydmax_2bit"):
        q = quantize_lloydmax_2bit(w, group_size=group_size, use_hadamard=True, hadamard_block=hadamard_block)
    else:
        raise ValueError(f"Unsupported 2-bit packing method: {method}")

    packed_u8 = pack_2bit(q["codes"])
    out_tensors: Dict[str, torch.Tensor] = {
        "fc1.qweight_u8": torch.from_numpy(packed_u8.copy()),
        "fc1.scales": torch.from_numpy(q["scales"].copy()),
    }
    if "zeros" in q:
        out_tensors["fc1.zeros"] = torch.from_numpy(q["zeros"].copy())

    for k, v in raw_np.items():
        if k == "fc1.weight":
            continue
        out_tensors[k] = torch.from_numpy(v.astype(np.float16).copy())

    meta = {
        "format": "temporal_softbus_q2_v1",
        "method": str(q["method"]),
        "group_size": str(group_size),
        "use_hadamard": "1" if q.get("use_hadamard", False) else "0",
        "hadamard_block": str(hadamard_block),
        "fc1_shape": f"{w.shape[0]}x{w.shape[1]}",
        "snr_db": f"{compute_snr_db(w, q['dequant']):.3f}",
    }
    save_file(out_tensors, str(dst_p), metadata=meta)
    src_bytes = src_p.stat().st_size
    dst_bytes = dst_p.stat().st_size
    return {
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "dst_kb": round(dst_bytes / 1024.0, 2),
        "compression_ratio": round(src_bytes / max(dst_bytes, 1), 2),
        "snr_db": round(compute_snr_db(w, q["dequant"]), 3),
        "method": q["method"],
        "group_size": group_size,
    }


def load_q2_cartridge(
    name: str,
    ckpt_dir: str | Path = "cartridges_q2",
    device: Any = "cpu",
    dtype: Any = None,
) -> nn.Module:
    """Load a real bit-packed 2-bit .safetensors cartridge directly into pure PyTorch."""
    import torch
    import torch.nn as nn
    from .torch_cartridges import CARTRIDGE_SPECS

    if dtype is None:
        dtype = torch.float32
    if name not in CARTRIDGE_SPECS:
        raise KeyError(f"Unknown cartridge '{name}'. Valid names: {sorted(CARTRIDGE_SPECS)}")
    spec = CARTRIDGE_SPECS[name]
    q2_fname = spec["filename"].replace("_fp16.safetensors", "_q2.safetensors")
    path = Path(ckpt_dir) / q2_fname
    if not path.exists():
        raise FileNotFoundError(f"Q2 cartridge not found: {path}")

    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}

    method = meta.get("method", "hadamard_lloydmax_2bit")
    group_size = int(meta.get("group_size", "64"))
    use_hadamard = meta.get("use_hadamard", "0") == "1"
    had_block = int(meta.get("hadamard_block", "64"))

    codes = unpack_2bit(tensors["fc1.qweight_u8"])
    scales = tensors["fc1.scales"].astype(np.float32).reshape(-1, 1)
    if method == "asym_2bit":
        zeros = tensors["fc1.zeros"].astype(np.float32).reshape(-1, 1)
        wq_work = (codes.reshape(-1, group_size).astype(np.float32) * scales + zeros).reshape(codes.shape)
    elif method == "sym_mse_2bit":
        wq_work = (SYM_4_CODEBOOK[codes.reshape(-1, group_size)] * scales).reshape(codes.shape)
    else:
        wq_work = (LLOYDMAX_4_CODEBOOK[codes.reshape(-1, group_size)] * scales).reshape(codes.shape)

    wq = block_hadamard(wq_work, had_block) if use_hadamard else wq_work

    state: Dict[str, torch.Tensor] = {
        "fc1.weight": torch.from_numpy(wq.astype(np.float32)).to(dtype=dtype)
    }
    for k, v in tensors.items():
        if k.startswith("fc1.qweight") or k in ("fc1.scales", "fc1.zeros"):
            continue
        state[k] = torch.from_numpy(v.astype(np.float32)).to(dtype=dtype)

    cls: Type[nn.Module] = spec["cls"]
    model = cls()
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


__all__ = [
    "LLOYDMAX_4_CODEBOOK",
    "SYM_4_CODEBOOK",
    "hadamard_matrix",
    "block_hadamard",
    "quantize_asym_2bit",
    "quantize_sym_mse_2bit",
    "quantize_lloydmax_2bit",
    "quantize_ternary_158",
    "quantize_sym_4bit",
    "pack_2bit",
    "unpack_2bit",
    "compute_snr_db",
    "pack_fp16_cartridge_to_q2",
    "load_q2_cartridge",
]
