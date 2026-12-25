#!/usr/bin/env python3
"""Generate publication-grade 300 DPI Okabe-Ito figures for TemporalSoftBus v6.1.

Fixes all visual issues flagged by the independent review:
  - fig1_architecture: clean vertical spacing inside all 4 boxes, zero overlap, lowercase delta_AB,
    and unified Auto-Soft-Factor DSL / Universal Tropical Solver block.
  - fig2_musr_all3_pareto: exact 63.8% OP bar label, non-overlapping 1.7B Direct/CoT labels,
    true dev-calibrated Llama-3.2-3B Cal point, and Q=1 end-to-end compile+solve markers.
  - fig3_cartridge_and_theory: Panel (a) updated from unified gate7_table2_clean_seed.json (M5).
  - fig5_cartridge_2bit_quant: exact KiB labels (~148 KiB, 1,029 KiB, g=256 135.5 KiB vs 1.58b 148 KiB).
  - fig6_shortcomings_closure: explicit '(Synthetic)' label on Panel (b) OOD plot & exact 62.5%/0.247 rounding.
  - fig7_auto_factor_graph: NEW 3-panel Gate 7 figure (diagnostics + MuSR MM Auto-SoftBus + AutoLogic-60).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

TSB_ROOT = Path(__file__).resolve().parent.parent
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
OI_DARK = "#1F2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def _rbox(ax, x, y, w, h, fc, ec, title, body, title_y=0.68, body_y=0.31, tfs=9.8, bfs=7.8):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.09",
        facecolor=fc, edgecolor=ec, linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=OI_DARK)
    ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center", fontsize=bfs, color="#374151", linespacing=1.32)


def plot_fig1() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.35), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    # Row (a)
    ax.text(0.25, 4.02, "(a) Hard Neuro-Symbolic / State-Machine Interface (Brittle UNSAT Collapse)", fontsize=11.0, fontweight="bold", color=OI_VERM)
    _rbox(ax, 0.25, 2.75, 2.35, 1.02, "#F9FAFB", OI_GRAY, "Narrative Scenes", r"$s_0,\; s_1,\; \dots,\; s_{T-1}$", title_y=0.66, body_y=0.28)
    _rbox(ax, 3.15, 2.75, 2.55, 1.02, "#FFF7ED", OI_VERM, "Frozen SLM (1.7B / 3B)", "Hard argmax T / F / loc", title_y=0.66, body_y=0.28)
    _rbox(ax, 6.25, 2.75, 2.55, 1.02, "#FFF7ED", OI_VERM, "Hard SAT / Argmax", "Zero flip tolerance", title_y=0.66, body_y=0.28)
    _rbox(ax, 9.35, 2.75, 2.40, 1.02, "#FEE2E2", OI_VERM, "UNSAT / Conflict", "73.9% UNSAT (TA)\n27.9% conflict (OP)", title_y=0.70, body_y=0.30)
    for x0, x1 in [(2.62, 3.13), (5.72, 6.23), (8.82, 9.33)]:
        ax.annotate("", xy=(x1, 3.26), xytext=(x0, 3.26), arrowprops=dict(arrowstyle="-|>", color=OI_VERM, lw=2.0, mutation_scale=13))

    # Row (b)
    ax.text(0.25, 2.18, "(b) Temporal SoftBus: Calibrated Soft-IR + 2-Bit Cartridges + Unified Min-Plus Solver", fontsize=11.0, fontweight="bold", color=OI_BLUE)
    _rbox(ax, 0.25, 0.68, 2.35, 1.24, "#F0F9FF", OI_BLUE, "Scenes / Chapters\nor Raw Text", "18-30 KiB/ch JSON\nor LLM-compiled DSL", title_y=0.72, body_y=0.29, tfs=9.4, bfs=7.5)
    _rbox(ax, 3.15, 0.68, 2.55, 1.24, "#F0F9FF", OI_BLUE, "Organ 1: Soft-IR\n(Frozen 1.7B / 3B)", "Factorized Yes/No +\nnull-A/B centered $\\delta_{AB}$", title_y=0.72, body_y=0.27, tfs=9.4, bfs=7.5)
    _rbox(ax, 6.25, 0.68, 2.55, 1.24, "#ECFDF5", OI_GREEN, "Organ 2: Cartridge\n(148 KiB 2-Bit Q2)", "Differentiable softmin\nresidual / single-pass", title_y=0.72, body_y=0.27, tfs=9.4, bfs=7.5)
    _rbox(ax, 9.35, 0.68, 2.40, 1.24, "#FFFBEB", OI_AMBER, "Organ 3: Exact Core\n(0.01–0.54 ms)", "Viterbi DP | $r_{s,t}$ Lie\nAuto-DSL Min-Plus", title_y=0.72, body_y=0.27, tfs=9.4, bfs=7.5)
    for x0, x1 in [(2.62, 3.13), (5.72, 6.23), (8.82, 9.33)]:
        col = OI_BLUE if x0 < 3.5 else (OI_GREEN if x0 < 6.5 else OI_AMBER)
        ax.annotate("", xy=(x1, 1.30), xytext=(x0, 1.30), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0, mutation_scale=13))

    # Bypass dashed arc from Organ 1 to Organ 3
    ax.annotate(
        "", xy=(9.48, 0.64), xytext=(5.55, 0.64),
        arrowprops=dict(arrowstyle="-|>", color=OI_GRAY, lw=1.6, ls="--", connectionstyle="arc3,rad=0.14", mutation_scale=12),
    )
    ax.text(7.52, 0.24, "zero-shot Soft-IR & Auto-DSL bypass (no task-specific training)", ha="center", va="center", fontsize=8.0, color=OI_GRAY)

    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig1_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_fig5() -> None:
    g6a = json.loads((RES_DIR / "gate6_cartridge_2bit_quant.json").read_text())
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
    ax.axhline(45.2, color=OI_GRAY, linestyle=":", linewidth=1.4, label="OP SeqConv+Soft-IR (1,139 KiB)")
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


def plot_fig6() -> None:
    g6b = json.loads((RES_DIR / "gate6_distill_and_boundary.json").read_text())
    g6c = json.loads((RES_DIR / "gate6_prefix_kv_and_clean_novels.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=300)

    ax = axes[0]
    kv = g6c["prefix_kv_benchmark"]
    labels = ["OP\n(per q)", "MM\n(per story)", "TA\n(per story)"]
    un = [kv[k]["unshared_ms_per_story"] for k in ("op", "mm", "ta")]
    ca = [kv[k]["cached_ms_per_story"] for k in ("op", "mm", "ta")]
    x = np.arange(3)
    ax.bar(x - 0.18, un, width=0.34, color=OI_GRAY, label="Unshared")
    bars_ca = ax.bar(x + 0.18, ca, width=0.34, color=OI_BLUE, label="Prefix-KV Cached")
    for i, b in enumerate(bars_ca):
        sp = kv[("op", "mm", "ta")[i]]["speedup_x"]
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + max(un) * 0.02, f"{sp:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=OI_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold", fontsize=8.5)
    ax.set_ylabel("Compile Latency (ms)")
    ax.set_title("(a) Exact Prefix-KV Compile Speedup")
    ax.legend(fontsize=8, frameon=True)

    ax = axes[1]
    ta_s = g6b["variable_scale_ood"]["ta_variable_scale"]
    skeys = ["P3_H3", "P4_H4", "P5_H5", "P6_H6"]
    xs = [3, 4, 5, 6]
    ax.plot(xs, [100 * ta_s[k]["softbus_acc"] for k in skeys], "o-", color=OI_BLUE, linewidth=2.2, label="Factor Graph (Perm-Inv)")
    ax.plot(xs, [100 * ta_s[k]["hard_sat_acc"] for k in skeys], "s--", color=OI_VERM, linewidth=2.0, label="Hard-SAT (95.5% @ P6)")
    ax.plot(xs, [100 * ta_s[k]["fixed_arity_3_upper_bound"] for k in skeys], "^:", color=OI_AMBER, linewidth=2.0, label="Fixed-3-Head Analyt. Ceiling")
    ax.set_xticks(xs)
    ax.set_xticklabels(["P=3\nH=3", "P=4\nH=4", "P=5\nH=5", "P=6\nH=6"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(20, 103)
    ax.set_title("(b) Synthetic Variable-Scale TA OOD")
    ax.legend(fontsize=7.3, frameon=True, loc="lower left")

    ax = axes[2]
    cw = g6c["clean_whodunit_8x12"]["methods"]
    mkeys = [("softbus", "SoftBus", OI_BLUE), ("no_recency", "No-Rec.", OI_SKY), ("no_lie", "No-Lie", OI_AMBER), ("mention_freq", "Mention", OI_GRAY), ("hard_sat", "Hard-SAT", OI_VERM)]
    vals = [100 * cw[k]["top1_acc"] for k, _, _ in mkeys]
    mrrs = [cw[k]["mean_mrr_second_half"] for k, _, _ in mkeys]
    cols = [c for _, _, c in mkeys]
    x = np.arange(len(mkeys))
    bars = ax.bar(x, mrrs, color=cols, width=0.62)
    for b, mrr, t1 in zip(bars, mrrs, vals):
        t1_s = f"{t1:.1f}%" if abs(t1 - round(t1)) > 0.05 else f"{t1:.0f}%"
        ax.text(b.get_x() + b.get_width() / 2.0, mrr + 0.02, f"{mrr:.3f}\n({t1_s})", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in mkeys], fontsize=8)
    ax.set_ylabel("Mean MRR₂ (Top-1 %)")
    ax.set_ylim(0, 1.15)
    ax.set_title("(c) CleanWhodunit-8×12 (Templated, 0% Mem.)")

    fig.tight_layout()
    out = FIG_DIR / "fig6_shortcomings_closure.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_fig2() -> None:
    g1_full = json.loads((RES_DIR / "gate1_musr_full_summary.json").read_text())
    g1_ta = json.loads((RES_DIR / "gate1_musr_team_summary.json").read_text())
    g4 = json.loads((RES_DIR / "gate4_tomi_and_scale.json").read_text())
    prov = json.loads((RES_DIR / "gate7_provenance_audit.json").read_text())

    fig, axes = plt.subplots(1, 4, figsize=(15.4, 4.05), dpi=300, gridspec_kw={"width_ratios": [1, 1, 1, 1.28]})
    short = ["Dir", "RAG", "CoT", "Hard", "SB-Def", "SB-Cal"]
    cols = [OI_GRAY, "#9CA3AF", OI_SKY, OI_VERM, "#6BAED6", OI_BLUE]

    # OP, MM, TA exact bars (list of dicts with 'name' & 'cluster_ci95')
    def _by_name(lst):
        return {d["name"]: d for d in lst}
    op_m = _by_name(g1_full["tasks"]["object_placements"]["methods"])
    mm_m = _by_name(g1_full["tasks"]["murder_mysteries"]["methods"])
    ta_m = _by_name(g1_ta["methods"])
    cfgs = [
        (axes[0], "OP (n=240, 60 clusters)", [op_m[k] for k in ("Direct", "RAG_Top3", "CoT", "Hard_State", "SoftBus_Def", "SoftBus_Cal")], "63.8"),
        (axes[1], "MM (n=234, 107 clusters)", [mm_m[k] for k in ("Direct", "RAG_Top3", "CoT", "Hard_SAT", "SoftBus_Def", "SoftBus_Cal")], "60.3"),
        (axes[2], "TA (n=234, 234 stories)", [ta_m[k] for k in ("Direct", "RAG_Top3", "CoT", "Hard_SAT", "SoftBus_Def", "SoftBus_Cal")], "69.2"),
    ]
    for ax, title, entries, top_lbl in cfgs:
        ys = [100 * e["accuracy"] for e in entries]
        lo = [ys[i] - 100 * e["cluster_ci95"][0] for i, e in enumerate(entries)]
        hi = [100 * e["cluster_ci95"][1] - ys[i] for i, e in enumerate(entries)]
        x = np.arange(len(short))
        ax.bar(x, ys, color=cols, yerr=[lo, hi], capsize=2.5, width=0.68)
        ax.text(5, ys[5] + hi[5] + 1.4, top_lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=OI_BLUE)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=24, ha="right", fontsize=8.0)
        ax.set_ylim(25, 84)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
    axes[0].set_ylabel("Accuracy (%) [Cluster 95% CI]")

    # Right Pareto panel: online solve + Q=1 end-to-end markers (M6)
    ax = axes[3]
    op120 = g4["op_120_cross_backbone"]["methods"]
    m6 = prov["m6_llama3b_op120_true_cal"]
    pts = [
        (0.11, 100 * m6["Llama3B_SoftBus_Def"]["accuracy"], "*", OI_GREEN, 180, f"3B SoftBus Def (online)\n({100*m6['Llama3B_SoftBus_Def']['accuracy']:.1f}%, p=.024)", (8, -6)),
        (m6["mean_extract_ms_per_q"], 100 * m6["Llama3B_SoftBus_Def"]["accuracy"], "P", OI_GREEN, 95, f"3B SoftBus (Q=1)\n(~{m6['mean_extract_ms_per_q']/1000:.1f} s/q)", (-54, -26)),
        (0.13, 100 * op120["Qwen17B_SoftBus_Cal"]["accuracy"], "o", OI_BLUE, 90, "1.7B SoftBus (online)\n(0.13 ms)", (10, -8)),
        (1621.4, 100 * op120["Qwen17B_SoftBus_Cal"]["accuracy"], "o", OI_SKY, 65, "1.7B (Q=1)", (6, -15)),
        (10592.0, 100 * m6["Qwen27B_Direct"]["accuracy"], "D", OI_AMBER, 90, "27B-8bit Dir\n(10.6 s)", (-46, 12)),
        (652.0, 100 * op120["Qwen17B_Direct"]["accuracy"], "o", OI_GRAY, 70, "1.7B Dir", (-36, -16)),
        (1344.0, 100 * op120["Llama3B_Direct"]["accuracy"], "^", OI_GRAY, 70, "3B Dir", (-2, 9)),
        (2483.0, 100 * op120["Qwen17B_CoT"]["accuracy"], "s", OI_SKY, 70, "1.7B CoT", (8, -12)),
    ]
    ax.axhline(100 * m6["Qwen27B_Direct"]["accuracy"], color=OI_AMBER, linestyle="--", linewidth=1.1, alpha=0.6)
    for xv, yv, mk, col, sz, lbl, off in pts:
        ax.scatter([xv], [yv], marker=mk, color=col, s=sz, edgecolor=OI_DARK, linewidth=0.6, zorder=4)
        ax.annotate(lbl, (xv, yv), textcoords="offset points", xytext=off, fontsize=6.6, color=OI_DARK)
    ax.set_xscale("log")
    ax.set_xlim(0.06, 26000)
    ax.set_ylim(34, 76)
    ax.set_xlabel("Latency (ms/query, log: online vs Q=1)")
    ax.set_ylabel("OP n=120 Acc (%)")
    ax.set_title("OP n=120 Pareto (30 clusters)", fontsize=9.8, fontweight="bold")

    fig.tight_layout()
    out = FIG_DIR / "fig2_musr_all3_pareto.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_fig3() -> None:
    t2 = json.loads((RES_DIR / "gate7_table2_clean_seed.json").read_text())
    th = json.loads((RES_DIR / "gate1_theory_verification.json").read_text())
    dec = json.loads((RES_DIR / "gate3_v3_gap_closure.json").read_text())["deception_stress_test"]
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 3.85), dpi=300)

    # Panel (a): unified M5 Table 2 (schema: t2[tk][mk] with OP SinglePass from gate6a)
    g6a_op_sp = json.loads((RES_DIR / "gate6_cartridge_2bit_quant.json").read_text())["tasks"]["op_singlepass"]["FP16"]
    ax = axes[0]
    tasks = [("op", "OP\n(n=256)"), ("mm", "MM\n(n=250)"), ("ta", "TA\n(n=250)")]
    keys = [("NoGraph_SoftIR", "No-Graph+IR", OI_VERM), ("SinglePass", "Single-Pass", OI_AMBER), ("ZeroShot_Def", "Zero-Shot Def", OI_SKY), ("Hybrid_Cartridge", "Hybrid Cart.", OI_BLUE)]
    x = np.arange(3)
    bw = 0.20
    for mi, (mk, ml, col) in enumerate(keys):
        vals, errs = [], []
        for tk, _ in tasks:
            entry = t2[tk].get(mk)
            if entry is None and tk == "op" and mk == "SinglePass":
                entry = g6a_op_sp
            if entry is None:
                vals.append(0.0); errs.append(0.0)
            else:
                vals.append(100 * entry["mean"])
                errs.append(100 * entry["std"])
        pos = x + (mi - 1.5) * bw
        bars = ax.bar(pos, vals, width=bw * 0.92, color=col, yerr=errs, capsize=2, label=ml)
        for b, v, er in zip(bars, vals, errs):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + er + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold" if mk == "Hybrid_Cartridge" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tasks], fontsize=8.5, fontweight="bold")
    ax.set_ylabel("4-Fold OOF Acc (%) [3-seed]")
    ax.set_ylim(0, 96)
    ax.set_title("(a) Unified Cartridges vs. Controls", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left", frameon=True)

    # Panel (b): Prop. 2 noise curve
    ax = axes[1]
    nc = th["op_noise_curve"]
    etas = [100 * r["eta"] for r in nc]
    ax.plot(etas, [100 * r["soft_acc"] for r in nc], "o-", color=OI_BLUE, lw=2, label="SoftBus DP")
    ax.plot(etas, [100 * r["hard_acc"] for r in nc], "s--", color=OI_VERM, lw=2, label="Hard-State")
    ax.fill_between(etas, [100 * r["hard_acc"] for r in nc], [100 * r["soft_acc"] for r in nc], color=OI_SKY, alpha=0.14)
    ax.set_xlabel("Polarity Flip Rate η (%)")
    ax.set_ylabel("Tracking Acc (%)")
    ax.set_ylim(35, 105)
    ax.set_title("(b) Prop. 2 Noise Curve", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=True)

    # Panel (c): Deception r_s transition
    ax = axes[2]
    dc = dec["curve"] if isinstance(dec, dict) and "curve" in dec else dec
    ps = [100 * r["p_lie"] for r in dc]
    ax.plot(ps, [100 * r["softbus_with_rs_acc"] for r in dc], "o-", color=OI_BLUE, lw=2, label="With r_s (SoftBus)")
    ax.plot(ps, [100 * r["softbus_no_lie_acc"] for r in dc], "^--", color=OI_AMBER, lw=1.8, label="No-Lie (r_s off)")
    ax.plot(ps, [100 * r["hard_sat_acc"] for r in dc], "s:", color=OI_VERM, lw=1.8, label="Hard-SAT")
    ax.set_xlabel("Culprit Alibi Lie Rate p_lie (%)")
    ax.set_ylabel("Whodunit Acc (%)")
    ax.set_ylim(63, 104)
    ax.set_title("(c) Deception r_s Transition", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.0, loc="lower left", frameon=True)

    # Panel (d): DP Scaling
    ax = axes[3]
    sc = th["dp_scaling_L4"]
    ts = [r["T_scenes"] for r in sc]
    ms = [r["mean_ms"] for r in sc]
    ax.plot(ts, ms, "D-", color=OI_GREEN, lw=2, label="Measured (L=4)")
    ax.text(ts[-1], ms[-1] + 0.14, f"{ms[-1]:.2f} ms", ha="right", fontsize=7.5)
    ax.set_xlabel("Number of Scenes T")
    ax.set_ylabel("Solve Time (ms)")
    ax.set_ylim(0, max(ms) * 1.2)
    ax.set_title("(d) Exact O(TL²) Scaling", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig3_cartridge_and_theory.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_fig7() -> None:
    prov = json.loads((RES_DIR / "gate7_provenance_audit.json").read_text())
    ag = json.loads((RES_DIR / "gate7_auto_graph.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.45), dpi=300)

    # Panel (a): Diagnostic Extraction vs Graph Expressivity (1.7B -> 3B delta & ToMi)
    ax = axes[0]
    diag = prov["gate7a_bottleneck_diagnostics"]
    tasks = ["OP\n(Extraction)", "TA\n(Mixed)", "MM\n(Graph Expr.)"]
    d_vals = [diag["op"]["llama3b_delta_pp"], diag["ta"]["llama3b_delta_pp"], diag["mm"]["llama3b_delta_pp"]]
    cols = [OI_BLUE if v > 0 else OI_VERM for v in d_vals]
    x = np.arange(3)
    bars = ax.bar(x, d_vals, color=cols, width=0.58)
    ax.axhline(0.0, color=OI_DARK, lw=1.0)
    for b, v in zip(bars, d_vals):
        y = v + (0.6 if v >= 0 else -1.5)
        ax.text(b.get_x() + b.get_width() / 2, y, f"{v:+.1f} pp", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontweight="bold", fontsize=8.5)
    ax.set_ylabel("Accuracy Gain: Qwen3-1.7B → Llama-3.2-3B (pp)")
    ax.set_ylim(-10, 17)
    ax.set_title("(a) Bottleneck Diagnosis (Fixed Graph)", fontsize=9.8, fontweight="bold")

    # Panel (b): MuSR MM n=60 Auto-Compiled Soft-Factor Graphs (no M/M/O template)
    ax = axes[1]
    mm_b = ag["gate7b_musr_mm_auto_graph_n60"]
    b_tags = [("qwen17b", "Qwen3-1.7B"), ("llama3b", "Llama-3.2-3B")]
    x = np.arange(2)
    bw = 0.25
    for mi, (mk, ml, col) in enumerate([
        ("direct", "Direct", OI_GRAY),
        ("auto_hardsat", "Auto-HardSAT\n(Logic-LM)", OI_VERM),
        ("auto_softbus", "Auto-SoftBus\n(Universal IR)", OI_BLUE),
    ]):
        ys = [100 * mm_b[t][mk]["accuracy"] for t, _ in b_tags]
        pos = x + (mi - 1) * bw
        bars = ax.bar(pos, ys, width=bw * 0.92, color=col, label=ml.replace("\n", " "))
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_ylim(0, 90)
    ax.set_title("(b) MuSR MM n=60 (Auto-Compiled Graph)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper left", frameon=True)

    # Panel (c): Unseen 4th Task Family AutoLogic-60
    ax = axes[2]
    al_b = ag["gate7c_autologic_60"]
    bw = 0.19
    for mi, (mk, ml, col) in enumerate([
        ("direct", "Direct", OI_GRAY),
        ("cot", "CoT", OI_SKY),
        ("auto_hardsat", "Auto-HardSAT", OI_VERM),
        ("auto_softbus", "Auto-SoftBus", OI_BLUE),
    ]):
        ys = [100 * al_b[t][mk]["accuracy"] for t, _ in b_tags]
        pos = x + (mi - 1.5) * bw
        bars = ax.bar(pos, ys, width=bw * 0.92, color=col, label=ml)
        for bi, (b, v) in enumerate(zip(bars, ys)):
            extra = f"\n({100*al_b[b_tags[bi][0]]['auto_hard_unsat_rate']:.0f}%U)" if mk == "auto_hardsat" else ""
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}{extra}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(c) Unseen AutoLogic-60 (No Task Solver)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.0, ncol=2, loc="upper left", frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig7_auto_factor_graph.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1()
    plot_fig5()
    plot_fig6()
    if (RES_DIR / "gate7_table2_clean_seed.json").exists():
        plot_fig3()
    if (RES_DIR / "gate7_provenance_audit.json").exists():
        plot_fig2()
    if (RES_DIR / "gate7_auto_graph.json").exists():
        plot_fig7()
