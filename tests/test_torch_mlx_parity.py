"""MLX <-> PyTorch numerical parity verification for all 5 FP16 cartridges.

Supports both:
  - Single-process execution when ``torch`` and ``mlx`` share an environment.
  - Cross-env CLI verification using ``--dump-mlx <out.npz>`` (in an MLX venv)
    followed by ``--compare-mlx <out.npz>`` (in a PyTorch env).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CART_DIR = REPO_ROOT / "cartridges"

NAMES = [
    ("op_temporal", "op_temporal_cartridge_fp16.safetensors"),
    ("op_singlepass", "op_singlepass_cartridge_fp16.safetensors"),
    ("mm_hybrid", "mm_hybrid_cartridge_fp16.safetensors"),
    ("mm_singlepass", "mm_singlepass_cartridge_fp16.safetensors"),
    ("ta_hybrid", "ta_hybrid_cartridge_fp16.safetensors"),
]


def _make_inputs() -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 2048)).astype(np.float32)
    x /= np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8
    return x


def dump_mlx_reference(out_path: Path) -> None:
    import mlx.core as mx
    import mlx.nn as mx_nn
    from safetensors import safe_open

    def _lin(x: mx.array, w: np.ndarray, b: np.ndarray) -> mx.array:
        return x @ mx.array(w.astype(np.float32)).T + mx.array(b.astype(np.float32))

    def _ln(x: mx.array, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> mx.array:
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.var(x, axis=-1, keepdims=True)
        return (x - mean) / mx.sqrt(var + eps) * mx.array(w.astype(np.float32)) + mx.array(b.astype(np.float32))

    x_mx = mx.array(_make_inputs())
    tensors: Dict[str, np.ndarray] = {}
    for name, fname in NAMES:
        with safe_open(str(CART_DIR / fname), framework="numpy") as f:
            raw = {k: f.get_tensor(k) for k in f.keys()}
        h = mx_nn.gelu(_ln(_lin(x_mx, raw["fc1.weight"], raw["fc1.bias"]), raw["ln.weight"], raw["ln.bias"]))
        if name == "ta_hybrid":
            sk = _lin(h, raw["fc2_skill.weight"], raw["fc2_skill.bias"])
            pr = _lin(h, raw["fc2_pair.weight"], raw["fc2_pair.bias"])
            mx.eval(sk, pr)
            tensors[f"{name}__skill"] = np.array(sk.tolist(), dtype=np.float32)
            tensors[f"{name}__pair"] = np.array(pr.tolist(), dtype=np.float32)
        else:
            out = _lin(h, raw["fc2.weight"], raw["fc2.bias"])
            mx.eval(out)
            tensors[name] = np.array(out.tolist(), dtype=np.float32)
    np.savez(str(out_path), **tensors)


def compare_pytorch_to_mlx(ref_path: Path) -> Dict[str, Dict[str, float | str]]:
    import torch
    from temporal_softbus.torch_cartridges import CARTRIDGE_SPECS, load_cartridge

    ref = np.load(str(ref_path))
    x_pt = torch.from_numpy(_make_inputs())
    report: Dict[str, Dict[str, float | str]] = {}

    for name, fname in NAMES:
        pt_model = load_cartridge(name, CART_DIR, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            if name == "ta_hybrid":
                pt_sk, pt_pr = pt_model(x_pt)
                ref_sk, ref_pr = ref[f"{name}__skill"], ref[f"{name}__pair"]
                d_sk = np.abs(pt_sk.numpy() - ref_sk)
                d_pr = np.abs(pt_pr.numpy() - ref_pr)
                ag_sk = int(np.sum(np.argmax(pt_sk.numpy(), -1) == np.argmax(ref_sk, -1)))
                ag_pr = int(np.sum(np.argmax(pt_pr.numpy(), -1) == np.argmax(ref_pr, -1)))
                max_d = float(max(d_sk.max(), d_pr.max()))
                mean_d = float(0.5 * (d_sk.mean() + d_pr.mean()))
                report[name] = {
                    "file": fname,
                    "max_abs_diff": max_d,
                    "mean_abs_diff": mean_d,
                    "argmax_match": f"{ag_sk}/16, {ag_pr}/16",
                    "outputs": "skill (3), pair (3)",
                }
                assert max_d < 1e-4, f"{name} parity failed: {max_d}"
                assert ag_sk == 16 and ag_pr == 16, f"{name} argmax mismatch"
            else:
                pt_np = pt_model(x_pt).numpy()
                ref_np = ref[name]
                diff = np.abs(pt_np - ref_np)
                ag = int(np.sum(np.argmax(pt_np, -1) == np.argmax(ref_np, -1)))
                max_d = float(diff.max())
                mean_d = float(diff.mean())
                report[name] = {
                    "file": fname,
                    "max_abs_diff": max_d,
                    "mean_abs_diff": mean_d,
                    "argmax_match": f"{ag}/16",
                    "outputs": f"{pt_np.shape[1]}-way logits",
                }
                assert max_d < 1e-4, f"{name} parity failed: {max_d}"
                assert ag == 16, f"{name} argmax mismatch"
    assert len(CARTRIDGE_SPECS) == len(report) == 5
    return report


def test_torch_load_and_forward_shapes() -> None:
    import torch
    from temporal_softbus.torch_cartridges import load_cartridge

    x_pt = torch.from_numpy(_make_inputs()[:2])
    expected = {
        "op_temporal": (2, 4),
        "op_singlepass": (2, 12),
        "mm_hybrid": (2, 10),
        "mm_singlepass": (2, 10),
    }
    for name, shape in expected.items():
        m = load_cartridge(name, CART_DIR)
        with torch.no_grad():
            assert tuple(m(x_pt).shape) == shape
    ta = load_cartridge("ta_hybrid", CART_DIR)
    with torch.no_grad():
        sk, pr = ta(x_pt)
        assert tuple(sk.shape) == (2, 3) and tuple(pr.shape) == (2, 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-mlx", type=Path, default=None)
    ap.add_argument("--compare-mlx", type=Path, default=None)
    args = ap.parse_args()
    if args.dump_mlx:
        dump_mlx_reference(args.dump_mlx)
        print(f"Dumped MLX reference -> {args.dump_mlx}")
    elif args.compare_mlx:
        rep = compare_pytorch_to_mlx(args.compare_mlx)
        print(json.dumps(rep, indent=2))
    else:
        tmp = Path("/tmp/tsb_mlx_ref.npz")
        dump_mlx_reference(tmp)
        print(json.dumps(compare_pytorch_to_mlx(tmp), indent=2))
