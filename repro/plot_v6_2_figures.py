#!/usr/bin/env python3
"""Generate publication-grade 300 DPI Okabe-Ito figures for TemporalSoftBus v6.2.

Upgrades from v6.1:
  - fig5_cartridge_2bit_quant: fix OP SeqConv+Soft-IR dashed reference line 45.2 -> 45.6 (exact M5).
  - fig7_auto_factor_graph: 4-panel Gate 7 figure covering:
      (a) Bottleneck diagnostics (OP/TA/MM 1.7B -> 3B delta),
      (b) External MuSR TA (n=60) requirement-decomposition Auto-SoftBus,
      (c) External FOLIO (n=204) Tropical Kleene-3 Auto-SoftBus vs Hard-Unanimity & Hard-K3,
      (d) AutoLogic-Noisy-60 (n=60) UNSAT rescue on identical LLM-compiled graphs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TSB_ROOT = Path(__file__).resolve().parent.parent
if str(TSB_ROOT) not in sys.path:
    sys.path.insert(0, str(TSB_ROOT))

from repro import plot_v6_1_figures as p61

RES_DIR = TSB_ROOT / "data" / "results"
FIG_DIR = TSB_ROOT / "paper" / "figures"

OI_BLUE = p61.OI_BLUE
OI_VERM = p61.OI_VERM
OI_GREEN = p61.OI_GREEN
OI_AMBER = p61.OI_AMBER
OI_MAG = p61.OI_MAG
OI_SKY = p61.OI_SKY
OI_GRAY = p61.OI_GRAY
OI_DARK = p61.OI_DARK


def plot_fig5_v62() -> None:
    g6a = json.loads((RES_DIR / "gate6_cartridge_2bit_quant.json").read_text())
    t2 = json.loads((RES_DIR / "gate7_table2_clean_seed.json").read_text())
    op_nograph = 100.0 * t2["op"]["NoGraph_SoftIR"]["mean"]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=300)

    ax = axes[0]
    sweep_keys = [
        ("Ternary_158_g64", "1.58b\n(148 KiB)"),
        ("Hadamard_LM_2bit_g256", "g256\n(136 KiB)"),
        ("Hadamard_LM_2bit_g128", "g128"),
        ("PTQ_Hadamard_LloydMax_2bit_g64", "g64"),
        ("Hadamard_LM_2bit_g32", "g32"),
        ("Sym_4bit_g64", "4b"),
        ("FP16", "FP16"),
    ]
    for tkey, label, col, mk in [
        ("op_hybrid", "OP Hybrid", OI_BLUE, "o"),
        ("mm_hybrid", "MM Hybrid", OI_AMBER, "s"),
        ("ta_hybrid", "TA Hybrid", OI_GREEN, "^"),
    ]:
        xs = [g6a["tasks"][tkey][k]["est_kb"] for k, _ in sweep_keys]
        ys = [100.0 * g6a["tasks"][tkey][k]["mean"] for k, _ in sweep_keys]
        ax.plot(xs, ys, marker=mk, color=col, linewidth=2.0, markersize=6, label=label)
        if tkey == "op_hybrid":
            offsets = {
                "1.58b\n(148 KiB)": (-22, -28),
                "g256\n(136 KiB)": (0, 18),
                "g64": (28, -14),
                "4b": (0, -15),
                "FP16": (-6, -15),
            }
            for (k, tag), x, y in zip(sweep_keys, xs, ys):
                if tag in offsets:
                    ax.annotate(tag, (x, y), textcoords="offset points", xytext=offsets[tag], ha="center", fontsize=7.2, color=col)
    ax.axhline(op_nograph, color=OI_GRAY, linestyle=":", linewidth=1.4, label=f"OP SeqConv+Soft-IR ({op_nograph:.1f}%)")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([135, 165, 275, 500, 1030])
    ax.set_xticklabels(["135", "165", "275", "500", "1,030"])
    ax.set_xlabel("On-Disk Cartridge Size (KiB, log scale)")
    ax.set_ylabel("3-Seed OOF Accuracy (%)")
    ax.set_title("(a) Bit-Width & Group-Size Pareto (RHT + Lloyd-Max)")
    ax.set_ylim(40, 79)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)

    ax = axes[1]
    methods = [
        ("FP16", "FP16\n(1,029 KiB)", OI_GRAY),
        ("PTQ_Asym_2bit_g64", "Asym-2b", OI_SKY),
        ("PTQ_SymMSE_2bit_g64", "SymMSE-2b", OI_AMBER),
        ("PTQ_LloydMax_2bit_g64", "LM-2b", OI_GREEN),
        ("PTQ_Hadamard_LloydMax_2bit_g64", "RHT+LM 2b", OI_BLUE),
        ("PTQ_AllLinear_LloydMax_2bit_g64", "AllLin 2b", OI_MAG),
        ("QAT_STE_LloydMax_2bit_g64", "QAT-STE 2b", OI_VERM),
    ]
    tasks = [("op_hybrid", "OP"), ("mm_hybrid", "MM"), ("ta_hybrid", "TA")]
    x = np.arange(len(tasks))
    bw = 0.115
    for mi, (mkey, mlabel, col) in enumerate(methods):
        means = [100.0 * g6a["tasks"][tk][mkey]["mean"] for tk, _ in tasks]
        stds = [100.0 * g6a["tasks"][tk][mkey]["std"] for tk, _ in tasks]
        pos = x + (mi - (len(methods) - 1) / 2.0) * bw
        ax.bar(pos, means, width=bw * 0.92, color=col, yerr=stds, capsize=2, label=mlabel.replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tasks], fontweight="bold")
    ax.set_ylabel("3-Seed OOF Accuracy (%)")
    ax.set_title("(b) 2-Bit Quantization Methods (g=64, ~148 KiB)")
    ax.set_ylim(45, 79)
    ax.legend(fontsize=6.8, ncol=4, loc="upper center", frameon=True, bbox_to_anchor=(0.5, 0.99))

    fig.tight_layout()
    out = FIG_DIR / "fig5_cartridge_2bit_quant.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_fig7_v62() -> None:
    prov = json.loads((RES_DIR / "gate7_provenance_audit.json").read_text())
    ag = json.loads((RES_DIR / "gate7_auto_graph.json").read_text())
    ext = json.loads((RES_DIR / "gate7_auto_graph_external.json").read_text())

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.35), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.05, 1.25, 1.05]})
    b_tags = [("qwen17b", "1.7B"), ("llama3b", "3B")]
    x = np.arange(2)

    # Panel (a): Diagnostic Extraction vs Graph Expressivity
    ax = axes[0]
    diag = prov["gate7a_bottleneck_diagnostics"]
    tasks = ["OP\n(Extract)", "TA\n(Mixed)", "MM\n(Graph)"]
    d_vals = [diag["op"]["llama3b_delta_pp"], diag["ta"]["llama3b_delta_pp"], diag["mm"]["llama3b_delta_pp"]]
    cols = [OI_BLUE if v > 0 else OI_VERM for v in d_vals]
    xd = np.arange(3)
    bars = ax.bar(xd, d_vals, color=cols, width=0.58)
    ax.axhline(0.0, color=OI_DARK, lw=1.0)
    for b, v in zip(bars, d_vals):
        y = v + (0.6 if v >= 0 else -1.2)
        ax.text(b.get_x() + b.get_width() / 2, y, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(tasks, fontweight="bold", fontsize=8.0)
    ax.set_ylabel("1.7B → 3B Gain (pp)")
    ax.set_ylim(-10.5, 11.5)
    ax.set_title("(a) Bottleneck Diagnosis", fontsize=9.6, fontweight="bold")

    # Panel (b): External MuSR TA (n=60)
    ax = axes[1]
    ta_b = ext["gate7d_musr_ta_auto_graph_n60"]
    bw = 0.19
    for mi, (mk, ml, col) in enumerate([
        ("direct", "Direct", OI_GRAY),
        ("cot", "CoT", OI_SKY),
        ("auto_hardsat", "HardSAT", OI_VERM),
        ("auto_softbus", "SoftBus", OI_BLUE),
    ]):
        ys = [100 * ta_b[t][mk]["accuracy"] for t, _ in b_tags]
        pos = x + (mi - 1.5) * bw
        bars = ax.bar(pos, ys, width=bw * 0.92, color=col, label=ml)
        for bi, (b, v) in enumerate(zip(bars, ys)):
            extra = f"\n{100*ta_b[b_tags[bi][0]]['auto_hard_unsat_rate']:.0f}%U" if mk == "auto_hardsat" else ""
            ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}{extra}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 96)
    ax.set_title("(b) Ext. MuSR TA (n=60)", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left", frameon=True)

    # Panel (c): External FOLIO (n=204)
    ax = axes[2]
    fo_b = ext["gate7e_folio_val_n204"]
    bw = 0.155
    for mi, (mk, ml, col) in enumerate([
        ("direct", "Dir", OI_GRAY),
        ("cot", "CoT", OI_SKY),
        ("auto_hardsat_unanimity", "Hard-U", OI_VERM),
        ("auto_hard_k3", "Hard-K3", OI_AMBER),
        ("auto_softbus", "Soft-K3", OI_BLUE),
    ]):
        ys = [100 * fo_b[t][mk]["accuracy"] for t, _ in b_tags]
        pos = x + (mi - 2.0) * bw
        bars = ax.bar(pos, ys, width=bw * 0.92, color=col, label=ml)
        for bi, (b, v) in enumerate(zip(bars, ys)):
            extra = f"\n{100*fo_b[b_tags[bi][0]]['auto_hard_unsat_rate']:.0f}%U" if mk == "auto_hardsat_unanimity" else ""
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}{extra}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
    ax.set_ylim(0, 82)
    ax.set_title("(c) Ext. FOLIO Val (n=204)", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=6.3, ncol=3, loc="upper left", frameon=True)

    # Panel (d): AutoLogic-Noisy-60 (n=60)
    ax = axes[3]
    al_b = ag["gate7c_autologic_60"]
    bw = 0.19
    for mi, (mk, ml, col) in enumerate([
        ("direct", "Direct", OI_GRAY),
        ("cot", "CoT", OI_SKY),
        ("auto_hardsat", "HardSAT", OI_VERM),
        ("auto_softbus", "SoftBus", OI_BLUE),
    ]):
        ys = [100 * al_b[t][mk]["accuracy"] for t, _ in b_tags]
        pos = x + (mi - 1.5) * bw
        bars = ax.bar(pos, ys, width=bw * 0.92, color=col, label=ml)
        for bi, (b, v) in enumerate(zip(bars, ys)):
            extra = f"\n{100*al_b[b_tags[bi][0]]['auto_hard_unsat_rate']:.0f}%U" if mk == "auto_hardsat" else ""
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}{extra}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_title("(d) AutoLogic-Noisy-60", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left", frameon=True)

    fig.tight_layout(w_pad=1.1)
    out = FIG_DIR / "fig7_auto_factor_graph.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig5_v62()
    if (RES_DIR / "gate7_auto_graph_external.json").exists():
        plot_fig7_v62()
