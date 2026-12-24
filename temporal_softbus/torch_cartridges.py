"""Pure-PyTorch FP16 compatibility cartridge loaders for Temporal SoftBus.

Zero MLX dependency: loads all 5 exported .safetensors checkpoints directly with
``safetensors.torch.load_file`` (promoted to FP32 for exact numerical parity with MLX).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def softmin_vec(x: torch.Tensor, tau: float = 0.35, dim: int = -1) -> torch.Tensor:
    """Smooth log-sum-exp tropical minimum: -tau * logsumexp(-x / tau)."""
    return -tau * torch.logsumexp(-x / tau, dim=dim)


class TemporalOPCartridge(nn.Module):
    """Hybrid Residual Temporal DP Cartridge (~1.01 MB FP16) for object placements."""

    def __init__(self, d_in: int = 2048, d_hid: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid, eps=1e-5)
        self.fc2 = nn.Linear(d_hid, 4)
        self.lam_move = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.lam_obs = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.lam_phys = nn.Parameter(torch.tensor(2.8, dtype=torch.float32))
        self.lam_init = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))

    def gates(self, h: torch.Tensor) -> torch.Tensor:
        z = F.gelu(self.ln(self.fc1(h)), approximate="none")
        return self.fc2(z)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gates(h)


class TemporalOPSinglePassCartridge(nn.Module):
    """Single-Pass Temporal DP Cartridge (~1.01 MB FP16): 1 forward/active scene -> 12 logits."""

    def __init__(self, d_in: int = 2048, d_hid: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid, eps=1e-5)
        self.fc2 = nn.Linear(d_hid, 12)
        self.lam_move = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.lam_obs = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.lam_phys = nn.Parameter(torch.tensor(2.8, dtype=torch.float32))
        self.lam_init = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))

    def forward_scenes(self, h: torch.Tensor) -> torch.Tensor:
        z = F.gelu(self.ln(self.fc1(h)), approximate="none")
        return self.fc2(z)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_scenes(h)


class TemporalMMHybridCartridge(nn.Module):
    """Hybrid Residual Unreliable-Narrator Cartridge (~1.01 MB FP16)."""

    def __init__(self, d_in: int = 2048, d_hid: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid, eps=1e-5)
        self.fc2 = nn.Linear(d_hid, 10)
        self.lam_lie_g = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.lam_lie_i = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.self_disc_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward_claims(self, h: torch.Tensor) -> torch.Tensor:
        z = F.gelu(self.ln(self.fc1(h)), approximate="none")
        return self.fc2(z)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_claims(h)


class TemporalMMSinglePassCartridge(nn.Module):
    """Single-Pass Unreliable-Narrator Cartridge (~1.01 MB FP16): 1 forward/claim -> 10 logits."""

    def __init__(self, d_in: int = 2048, d_hid: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid, eps=1e-5)
        self.fc2 = nn.Linear(d_hid, 10)
        self.lam_lie_g = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.lam_lie_i = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def forward_claims(self, h: torch.Tensor) -> torch.Tensor:
        z = F.gelu(self.ln(self.fc1(h)), approximate="none")
        return self.fc2(z)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_claims(h)


class TemporalTACartridge(nn.Module):
    """Hybrid / Single-Pass Role-Synergy Cartridge (~1.01 MB FP16) for team allocation."""

    def __init__(self, d_in: int = 2048, d_hid: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln = nn.LayerNorm(d_hid, eps=1e-5)
        self.fc2_skill = nn.Linear(d_hid, 3)
        self.fc2_pair = nn.Linear(d_hid, 3)
        self.lam_syn = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.lam_skill = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def _trunk(self, h: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.ln(self.fc1(h)), approximate="none")

    def skill_probs(self, h: torch.Tensor, base: Optional[torch.Tensor] = None) -> torch.Tensor:
        lg = self.fc2_skill(self._trunk(h))
        if base is not None:
            return torch.softmax(torch.log(base + 1e-4) + 0.7 * torch.tanh(lg), dim=-1)
        return torch.softmax(lg, dim=-1)

    def pair_probs(self, h: torch.Tensor, base: Optional[torch.Tensor] = None) -> torch.Tensor:
        lg = self.fc2_pair(self._trunk(h))
        if base is not None:
            return torch.softmax(torch.log(base + 1e-4) + 0.7 * torch.tanh(lg), dim=-1)
        return torch.softmax(lg, dim=-1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self._trunk(h)
        return self.fc2_skill(z), self.fc2_pair(z)


CARTRIDGE_SPECS: Dict[str, Dict[str, Any]] = {
    "op_temporal": {
        "filename": "op_temporal_cartridge_fp16.safetensors",
        "cls": TemporalOPCartridge,
        "role": "Hybrid residual temporal DP gate head (MuSR OP)",
        "benchmark": "MuSR Object Placements (n=256)",
    },
    "op_singlepass": {
        "filename": "op_singlepass_cartridge_fp16.safetensors",
        "cls": TemporalOPSinglePassCartridge,
        "role": "Single-pass temporal DP potential head (MuSR OP)",
        "benchmark": "MuSR Object Placements (n=256)",
    },
    "mm_hybrid": {
        "filename": "mm_hybrid_cartridge_fp16.safetensors",
        "cls": TemporalMMHybridCartridge,
        "role": "Hybrid residual unreliable-narrator head (MuSR MM)",
        "benchmark": "MuSR Murder Mysteries (n=250)",
    },
    "mm_singlepass": {
        "filename": "mm_singlepass_cartridge_fp16.safetensors",
        "cls": TemporalMMSinglePassCartridge,
        "role": "Single-pass unreliable-narrator head (MuSR MM)",
        "benchmark": "MuSR Murder Mysteries (n=250)",
    },
    "ta_hybrid": {
        "filename": "ta_hybrid_cartridge_fp16.safetensors",
        "cls": TemporalTACartridge,
        "role": "Hybrid residual role-synergy head (MuSR TA)",
        "benchmark": "MuSR Team Allocation (n=250)",
    },
}


def load_cartridge(
    name: str,
    ckpt_dir: str | Path = "cartridges",
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Load an exported FP16 Temporal SoftBus cartridge into pure PyTorch."""
    if name not in CARTRIDGE_SPECS:
        raise KeyError(f"Unknown cartridge '{name}'. Valid names: {sorted(CARTRIDGE_SPECS)}")
    spec = CARTRIDGE_SPECS[name]
    path = Path(ckpt_dir) / spec["filename"]
    if not path.exists():
        raise FileNotFoundError(f"Cartridge checkpoint not found: {path}")
    cls: Type[nn.Module] = spec["cls"]
    model = cls()
    raw = load_file(str(path), device="cpu")
    state = {k: v.to(dtype=dtype) for k, v in raw.items()}
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


def op_soft_energy_torch(
    model: TemporalOPCartridge,
    item: Dict[str, Any],
    H_item: torch.Tensor,
    tau: float = 0.20,
) -> torch.Tensor:
    """Differentiable tropical Viterbi DP energy for MuSR OP (matches MLX)."""
    locs = item["choices"]
    L = len(locs)
    eps = 1e-4
    device = model.lam_phys.device
    dtype = model.lam_phys.dtype

    lam_p = torch.clamp(model.lam_phys, min=0.05)
    lam_i = torch.clamp(model.lam_init, min=0.0)
    lam_m = torch.clamp(model.lam_move, min=0.0)
    lam_o = torch.clamp(model.lam_obs, min=0.0)
    eye = torch.eye(L, device=device, dtype=dtype)
    align_mat = (1.0 - eye) * lam_p
    init_mat = (1.0 - eye) * lam_i
    dp = align_mat
    scenes = item["scenes"]
    t_init = next((t for t, sc in enumerate(scenes) if sc["phys_probs"].get("NONE", 1.0) < 0.90), 0)
    g_all = model.gates(H_item) if H_item.shape[0] > 0 else None
    g_ptr = 0
    for t, sc in enumerate(scenes):
        pp_loc = torch.tensor(
            [max(float(sc["phys_probs"].get(c, 0.0)), 0.0) for c in locs],
            device=device,
            dtype=dtype,
        )
        pp_none = torch.tensor(max(float(sc["phys_probs"].get("NONE", 0.0)), 0.0), device=device, dtype=dtype)
        op_loc = torch.tensor(
            [max(float(sc["obs_probs"].get(c, 0.0)), 0.0) for c in locs],
            device=device,
            dtype=dtype,
        )
        op_none = torch.tensor(max(float(sc["obs_probs"].get("NONE", 0.0)), 0.0), device=device, dtype=dtype)
        if sc.get("active", False) and g_all is not None:
            gt = g_all[g_ptr]
            g_ptr += 1
            lp_n = torch.log(pp_none + eps) + torch.tanh(gt[0])
            lo_n = torch.log(op_none + eps) + torch.tanh(gt[1])
            sp = torch.exp(0.3 * torch.tanh(gt[2]))
            so = torch.exp(0.3 * torch.tanh(gt[3]))
            p_all = torch.softmax(torch.cat([torch.log(pp_loc + eps) * sp, lp_n.unsqueeze(0)], dim=0), dim=0)
            o_all = torch.softmax(torch.cat([torch.log(op_loc + eps) * so, lo_n.unsqueeze(0)], dim=0), dim=0)
            pp_loc, pp_none = p_all[:L], p_all[L]
            op_loc, op_none = o_all[:L], o_all[L]
        c_m0, c_o0 = -torch.log(pp_none + eps), -torch.log(op_none + eps)
        c_m1, c_o1 = -torch.log(pp_loc + eps) + lam_m, -torch.log(op_loc + eps) + lam_o
        init_pen = init_mat if t == t_init else 0.0
        best_x = softmin_vec(dp, tau=tau, dim=0)
        best_b = softmin_vec(dp, tau=tau, dim=1)
        best_all = softmin_vec(best_x, tau=tau, dim=0)
        dp = softmin_vec(
            torch.stack(
                [
                    dp + c_m0 + c_o0 + init_pen,
                    best_x.unsqueeze(0) + c_m1.unsqueeze(1) + c_o0 + init_pen,
                    best_b.unsqueeze(1) + c_m0 + c_o1.unsqueeze(0) + align_mat + init_pen,
                    best_all + c_m1.unsqueeze(1) + c_o1.unsqueeze(0) + align_mat + init_pen,
                ],
                dim=0,
            ),
            tau=tau,
            dim=0,
        )
    return softmin_vec(dp, tau=tau, dim=0)


def _mm_factor_energy_torch(
    w_self: torch.Tensor,
    pm: torch.Tensor,
    pv: torch.Tensor,
    po: torch.Tensor,
    lam_g: torch.Tensor,
    lam_i: torch.Tensor,
    self_disc: torch.Tensor,
    tau: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    eps = 1e-4

    def _costs(p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c0 = -torch.log(p[:, 0] + 0.5 * p[:, 2] + eps)
        c1 = -torch.log(p[:, 1] + 0.5 * p[:, 2] + eps)
        m = torch.minimum(c0, c1)
        return c0 - m, c1 - m

    cm0, cm1 = _costs(pm)
    cv0, cv1 = _costs(pv)
    co0, co1 = _costs(po)
    w_obj = 1.0 - w_self
    c_true = cm1 + cv1 + co1
    g_e = softmin_vec(
        torch.stack([torch.sum((w_obj + (1.0 - self_disc) * w_self) * c_true) + lam_g, torch.sum(c_true)]),
        tau=tau,
        dim=0,
    )
    inn_opts = []
    for M in (0, 1):
        for V in (0, 1):
            for O in (0, 1):
                if M == 1 and V == 1 and O == 1:
                    continue
                ct = (cm1 if M else cm0) + (cv1 if V else cv0) + (co1 if O else co0)
                inn_opts.append(torch.sum(ct))
                inn_opts.append(torch.sum((w_obj + (1.0 - self_disc) * w_self) * ct) + lam_i)
    return g_e, softmin_vec(torch.stack(inn_opts), tau=tau, dim=0)


def mm_energy_torch(
    model: nn.Module,
    sus_H: List[torch.Tensor],
    sus_base: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    tau: float = 0.4,
) -> torch.Tensor:
    """Differentiable unreliable-narrator factor-graph energy for MuSR MM (matches MLX)."""
    lam_g = torch.clamp(model.lam_lie_g, min=0.05)  # type: ignore[arg-type]
    lam_i = torch.clamp(model.lam_lie_i, min=0.1)   # type: ignore[arg-type]
    device = lam_g.device
    dtype = lam_g.dtype
    self_disc = (
        torch.sigmoid(model.self_disc_logit)  # type: ignore[arg-type]
        if hasattr(model, "self_disc_logit")
        else torch.tensor(0.5, device=device, dtype=dtype)
    )
    g_es, i_es = [], []
    for s_idx, Hs in enumerate(sus_H):
        if Hs.shape[0] == 0:
            z = torch.tensor(0.0, device=device, dtype=dtype)
            g_es.append(z)
            i_es.append(z)
            continue
        out = model.forward_claims(Hs)  # type: ignore[operator]
        if sus_base is None:
            ws = torch.sigmoid(out[:, 0])
            pm = torch.softmax(out[:, 1:4], dim=-1)
            pv = torch.softmax(out[:, 4:7], dim=-1)
            po = torch.softmax(out[:, 7:10], dim=-1)
        else:
            b_ws, b_pm, b_pv, b_po = sus_base[s_idx]
            eps = 1e-4
            ws = torch.sigmoid(torch.log((b_ws + eps) / (1.0 - b_ws + eps)) + 0.5 * torch.tanh(out[:, 0]))
            pm = torch.softmax(torch.log(b_pm + eps) + 0.7 * torch.tanh(out[:, 1:4]), dim=-1)
            pv = torch.softmax(torch.log(b_pv + eps) + 0.7 * torch.tanh(out[:, 4:7]), dim=-1)
            po = torch.softmax(torch.log(b_po + eps) + 0.7 * torch.tanh(out[:, 7:10]), dim=-1)
        ge, ie = _mm_factor_energy_torch(ws, pm, pv, po, lam_g, lam_i, self_disc, tau)
        g_es.append(ge)
        i_es.append(ie)
    return torch.stack([g_es[0] + i_es[1], g_es[1] + i_es[0]])


def ta_energy_torch(
    model: TemporalTACartridge,
    item: Dict[str, Any],
    hs_s: torch.Tensor,
    hs_p: torch.Tensor,
    s_keys: List[str],
    p_keys: List[str],
    use_hybrid: bool = True,
) -> torch.Tensor:
    """Differentiable relational factor-graph energy for MuSR TA (matches MLX)."""
    eps = 1e-4
    device = model.lam_skill.device
    dtype = model.lam_skill.dtype
    b_s = torch.tensor([item["skill_probs"][k] for k in s_keys], device=device, dtype=dtype) if use_hybrid else None
    b_p = torch.tensor([item["pair_probs"][k] for k in p_keys], device=device, dtype=dtype) if use_hybrid else None
    ps = model.skill_probs(hs_s, base=b_s)
    pp = model.pair_probs(hs_p, base=b_p)
    s_map = {k: i for i, k in enumerate(s_keys)}
    p_map = {k: i for i, k in enumerate(p_keys)}

    def _c(row: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c0 = -torch.log(row[0] + 0.5 * row[2] + eps)
        c1 = -torch.log(row[1] + 0.5 * row[2] + eps)
        m = torch.minimum(c0, c1)
        return c0 - m, c1 - m

    lam_sk = torch.clamp(model.lam_skill, min=0.05)
    lam_sy = torch.clamp(model.lam_syn, min=0.05)
    es = []
    for assign in item["choices"]:
        e = torch.tensor(0.0, device=device, dtype=dtype)
        for p, r in assign.items():
            _, cg = _c(ps[s_map[f"{p}||{r}"]])
            e = e + lam_sk * cg
        people = sorted(assign.keys())
        for p1, p2 in combinations(people, 2):
            c_cl, c_sy = _c(pp[p_map[f"{p1}||{p2}"]])
            e = e + lam_sy * (c_sy if assign[p1] == assign[p2] else c_cl)
        es.append(e)
    return torch.stack(es)


__all__ = [
    "CARTRIDGE_SPECS",
    "TemporalOPCartridge",
    "TemporalOPSinglePassCartridge",
    "TemporalMMHybridCartridge",
    "TemporalMMSinglePassCartridge",
    "TemporalTACartridge",
    "load_cartridge",
    "softmin_vec",
    "op_soft_energy_torch",
    "mm_energy_torch",
    "ta_energy_torch",
]
