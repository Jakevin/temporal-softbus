"""Unit tests for real bit-packed 2-bit Temporal SoftBus cartridge quantization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from temporal_softbus.quant2bit import (
    block_hadamard,
    hadamard_matrix,
    load_q2_cartridge,
    pack_2bit,
    pack_fp16_cartridge_to_q2,
    quantize_asym_2bit,
    quantize_lloydmax_2bit,
    quantize_sym_mse_2bit,
    unpack_2bit,
)
from temporal_softbus.torch_cartridges import CARTRIDGE_SPECS


def test_hadamard_orthogonality_and_involution() -> None:
    h = hadamard_matrix(64)
    err = float(np.max(np.abs(h.T @ h - np.eye(64, dtype=np.float32))))
    assert err < 1e-6, f"H64 not orthogonal: {err}"
    rng = np.random.default_rng(7)
    w = rng.standard_normal((16, 256)).astype(np.float32)
    inv_err = float(np.max(np.abs(block_hadamard(block_hadamard(w, 64), 64) - w)))
    assert inv_err < 1e-5, f"Block Hadamard not involutive: {inv_err}"


def test_pack_unpack_2bit_exact() -> None:
    rng = np.random.default_rng(123)
    codes = rng.integers(0, 4, size=(256, 2048), dtype=np.uint8)
    packed = pack_2bit(codes)
    assert packed.shape == (256, 512) and packed.dtype == np.uint8
    unpacked = unpack_2bit(packed)
    assert np.array_equal(codes, unpacked)


def test_all_5_cartridges_pack_reload_parity_and_size(tmp_path: Path) -> None:
    src_dir = REPO_ROOT / "cartridges"
    for name, spec in CARTRIDGE_SPECS.items():
        src_p = src_dir / spec["filename"]
        q2_name = spec["filename"].replace("_fp16.safetensors", "_q2.safetensors")
        dst_p = tmp_path / q2_name
        info = pack_fp16_cartridge_to_q2(src_p, dst_p, method="hadamard_lloydmax", group_size=64)
        assert dst_p.stat().st_size < 160 * 1024, f"{q2_name} too large: {info['dst_kb']} KB"
        assert info["compression_ratio"] > 6.4, f"{q2_name} low ratio: {info['compression_ratio']}x"

        with safe_open(str(src_p), framework="numpy") as f:
            w_orig = f.get_tensor("fc1.weight").astype(np.float32)
        expected = quantize_lloydmax_2bit(w_orig, group_size=64, use_hadamard=True)["dequant"]
        reloaded = load_q2_cartridge(name, tmp_path, device="cpu", dtype=torch.float32)
        w_rel = reloaded.fc1.weight.detach().numpy()
        max_err = float(np.max(np.abs(w_rel - expected)))
        assert max_err < 1e-5, f"{name} reload diff {max_err}"


def test_all_methods_roundtrip(tmp_path: Path) -> None:
    src_p = REPO_ROOT / "cartridges" / "op_temporal_cartridge_fp16.safetensors"
    for method in ("asym_2bit", "sym_mse_2bit", "lloydmax_2bit", "hadamard_lloydmax"):
        dst_p = tmp_path / f"op_temporal_{method}.safetensors"
        info = pack_fp16_cartridge_to_q2(src_p, dst_p, method=method, group_size=64)
        assert info["dst_kb"] < 165.0
        assert info["snr_db"] > 6.0


def test_committed_cartridges_q2_manifest_integrity() -> None:
    import hashlib
    import json

    q2_dir = REPO_ROOT / "cartridges_q2"
    manifest = json.loads((q2_dir / "manifest.json").read_text())
    entries = manifest["cartridges"]
    assert len(entries) == 5, f"Expected 5 committed Q2 cartridges, got {len(entries)}"
    for meta in entries:
        name = meta["id"]
        fpath = q2_dir / meta["filename"]
        assert fpath.exists(), f"Missing committed Q2 file: {fpath}"
        raw = fpath.read_bytes()
        assert len(raw) == meta["dst_bytes"], f"{name} byte mismatch: {len(raw)} vs {meta['dst_bytes']}"
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == meta["sha256"], f"{name} SHA-256 mismatch"
        model = load_q2_cartridge(name, q2_dir, device="cpu", dtype=torch.float32)
        h = torch.zeros(2, 2048, dtype=torch.float32)
        out = model.fc1(h)
        assert torch.isfinite(out).all(), f"{name} non-finite fc1 output"

