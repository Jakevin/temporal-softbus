#!/usr/bin/env python3
"""Generate publication-grade 300 DPI Okabe-Ito figures for Gate 6:
  - paper/figures/fig5_cartridge_2bit_quant.png (2-bit Pareto & Method Comparison)
  - paper/figures/fig6_shortcomings_closure.png (3-panel Shortcomings Closure Suite)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TSB_ROOT = Path("/Volumes/1Tb/projects/temporal-softbus")
RES_DIR = TSB_ROOT / "data" / "results"
FIG_DIR = TSB_ROOT / "paper" / "figures"

# Okabe-Ito palette
OI_BLUE = "#0072B2"
OI_VERM = "#D55E00"
OI_GREEN = "#009E73"
OI_AMBER = "#E69F00"
OI_MAG = "#CC79A7"
OI_SKY = "#56B4E9"
OI_GRAY = "#6B7280"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def plot_fig5() -> None:
    g6a = json.loads((RES_DIR / "gate6_cartridge_2bit_quant.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=300)

    # Panel (a): Pareto Accuracy vs On-Disk Size (KB) for OP / MM / TA Hybrid
    ax = axes[0]
    sweep_keys = [
        ("Ternary_158_g64", "1.58b"),
        ("Hadamard_LM_2bit_g256", "g256"),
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
            offsets = {"1.58b": (-10, -14), "g64": (14, -14), "4b": (0, -14), "FP16": (-6, -14)}
            for (k, tag), x, y in zip(sweep_keys, xs, ys):
                if tag in offsets:
                    ax.annotate(tag, (x, y), textcoords="offset points", xytext=offsets[tag], ha="center", fontsize=7.5, color=col)
    ax.axhline(45.2, color=OI_GRAY, linestyle=":", linewidth=1.4, label="OP SeqConv+Soft-IR (1,166 KB)")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([135, 165, 275, 500, 1030])
    ax.set_xticklabels(["135", "165", "275", "500", "1030"])
    ax.set_xlabel("On-Disk Cartridge Size (KB, log scale)")
    ax.set_ylabel("3-Seed OOF Accuracy (%)")
    ax.set_title("(a) Bit-Width & Group-Size Pareto (RHT + Lloyd-Max)")
    ax.set_ylim(40, 78)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)

    # Panel (b): Method Comparison Bars (g=64) across OP / MM / TA Hybrid
    ax = axes[1]
    methods = [
        ("FP16", "FP16\n(1.03 MB)", OI_GRAY),
        ("PTQ_Asym_2bit_g64", "Asym-2b", OI_SKY),
        ("PTQ_SymMSE_2bit_g64", "SymMSE-2b", OI_AMBER),
        ("PTQ_LloydMax_2bit_g64", "LM-2b", OI_GREEN),
        ("PTQ_Hadamard_LloydMax_2bit_g64", "RHT+LM\n2b", OI_BLUE),
        ("PTQ_AllLinear_LloydMax_2bit_g64", "AllLin\n2b", OI_MAG),
        ("QAT_STE_LloydMax_2bit_g64", "QAT-STE\n2b", OI_VERM),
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
    ax.set_title("(b) 2-Bit Quantization Methods (g=64, ~143 KB)")
    ax.set_ylim(45, 79)
    ax.legend(fontsize=6.8, ncol=4, loc="upper center", frameon=True, bbox_to_anchor=(0.5, 0.99))

    fig.tight_layout()
    out = FIG_DIR / "fig5_cartridge_2bit_quant.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_fig6() -> None:
    g6b = json.loads((RES_DIR / "gate6_distill_and_boundary.json").read_text())
    g6c = json.loads((RES_DIR / "gate6_prefix_kv_and_clean_novels.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=300)

    # Panel (a): Shared-Prefix KV Compile Speedup (ms/story)
    ax = axes[0]
    kv = g6c["prefix_kv_benchmark"]
    labels = ["OP", "MM", "TA"]
    un = [kv[k]["unshared_ms_per_story"] for k in ("op", "mm", "ta")]
    ca = [kv[k]["cached_ms_per_story"] for k in ("op", "mm", "ta")]
    x = np.arange(3)
    ax.bar(x - 0.18, un, width=0.34, color=OI_GRAY, label="Unshared")
    bars_ca = ax.bar(x + 0.18, ca, width=0.34, color=OI_BLUE, label="Prefix-KV Cached")
    for i, b in enumerate(bars_ca):
        sp = kv[("op", "mm", "ta")[i]]["speedup_x"]
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + max(un) * 0.02, f"{sp:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OI_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Compile Latency (ms / story)")
    ax.set_title("(a) Exact Prefix-KV Compile Speedup")
    ax.legend(fontsize=8, frameon=True)

    # Panel (b): Variable-Scale OOD Generalization (TA |P|,|H| = 3..6)
    ax = axes[1]
    ta_s = g6b["variable_scale_ood"]["ta_variable_scale"]
    skeys = ["P3_H3", "P4_H4", "P5_H5", "P6_H6"]
    xs = [3, 4, 5, 6]
    ax.plot(xs, [100 * ta_s[k]["softbus_acc"] for k in skeys], "o-", color=OI_BLUE, linewidth=2.2, label="Factor Graph (Perm-Inv)")
    ax.plot(xs, [100 * ta_s[k]["hard_sat_acc"] for k in skeys], "s--", color=OI_VERM, linewidth=2.0, label="Hard-SAT")
    ax.plot(xs, [100 * ta_s[k]["fixed_arity_3_upper_bound"] for k in skeys], "^:", color=OI_AMBER, linewidth=2.0, label="Fixed-3-Head Ceiling")
    ax.set_xticks(xs)
    ax.set_xticklabels(["P=3\nH=3", "P=4\nH=4", "P=5\nH=5", "P=6\nH=6"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(20, 102)
    ax.set_title("(b) Variable-Scale TA OOD Boundary")
    ax.legend(fontsize=7.6, frameon=True, loc="lower left")

    # Panel (c): CleanWhodunit-8x12 & Anonymized Styles Coref Audit
    ax = axes[2]
    cw = g6c["clean_whodunit_8x12"]["methods"]
    mkeys = [("softbus", "SoftBus", OI_BLUE), ("no_recency", "No-Rec.", OI_SKY), ("no_lie", "No-Lie", OI_AMBER), ("mention_freq", "Mention", OI_GRAY), ("hard_sat", "Hard-SAT", OI_VERM)]
    vals = [100 * cw[k]["top1_acc"] for k, _, _ in mkeys]
    mrrs = [cw[k]["mean_mrr_second_half"] for k, _, _ in mkeys]
    cols = [c for _, _, c in mkeys]
    x = np.arange(len(mkeys))
    bars = ax.bar(x, mrrs, color=cols, width=0.62)
    for b, mrr, t1 in zip(bars, mrrs, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, mrr + 0.02, f"{mrr:.2f}\n({t1:.0f}%)", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in mkeys], fontsize=8)
    ax.set_ylabel("Mean MRR₂ (Top-1 %)")
    ax.set_ylim(0, 1.15)
    ax.set_title("(c) CleanWhodunit-8×12 (0% Memorization)")

    fig.tight_layout()
    out = FIG_DIR / "fig6_shortcomings_closure.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig5()
    plot_fig6()
