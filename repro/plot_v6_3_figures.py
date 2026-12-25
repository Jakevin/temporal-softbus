#!/usr/bin/env python3
"""Generate publication-grade 4-panel fig7_auto_factor_graph for TemporalSoftBus v6.3.

Panels:
  (a) External BBH Logical Deduction-5 (n=150): Direct, CoT-512, Auto-HardSAT, Auto-SoftBus.
  (b) Held-Out MuSR TA (n=234): Direct, CoT-512, Auto-HardSAT, Auto-SoftBus.
  (c) External FOLIO Val (n=204): Direct, CoT, Hard-U, Hard-K3, Soft-K3 (scope boundary).
  (d) AutoLogic-Noisy-60 (n=60): Direct, CoT, Auto-HardSAT, Auto-SoftBus.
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
OI_AMBER = p61.OI_AMBER
OI_SKY = p61.OI_SKY
OI_GRAY = p61.OI_GRAY


def plot_fig7_v63() -> None:
    ag = json.loads((RES_DIR / "gate7_auto_graph.json").read_text())
    ext = json.loads((RES_DIR / "gate7_auto_graph_external.json").read_text())
    v63 = json.loads((RES_DIR / "gate7_ta234_and_bbh150.json").read_text())

    fig, axes = plt.subplots(1, 4, figsize=(16.2, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.05, 1.22, 1.05]})
    b_tags = [("qwen17b", "1.7B"), ("llama3b", "3B")]
    x = np.arange(2)

    def _bar4(ax, data, title, ylim, cot_key="cot", cot_lbl="CoT-512"):
        bw = 0.19
        for mi, (mk, ml, col) in enumerate([
            ("direct", "Direct", OI_GRAY),
            (cot_key, cot_lbl, OI_SKY),
            ("auto_hardsat", "HardSAT", OI_VERM),
            ("auto_softbus", "SoftBus", OI_BLUE),
        ]):
            ys = [100 * data[t][mk]["accuracy"] for t, _ in b_tags]
            pos = x + (mi - 1.5) * bw
            bars = ax.bar(pos, ys, width=bw * 0.92, color=col, label=ml)
            for bi, (b, v) in enumerate(zip(bars, ys)):
                extra = f"\n{100*data[b_tags[bi][0]]['auto_hard_unsat_rate']:.0f}%U" if mk == "auto_hardsat" else ""
                ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.0f}{extra}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
        ax.set_ylim(0, ylim)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=6.3, ncol=2, loc="upper left", frameon=True)

    # (a) External BBH Logical Deduction-5 (n=150)
    _bar4(axes[0], v63["gate7f_ext_bbh_ld5_n150"], "(a) Ext. BBH LD-5 (n=150)", 102, cot_key="cot_512", cot_lbl="CoT-512")
    axes[0].set_ylabel("Accuracy (%)")

    # (b) Held-Out MuSR TA (n=234)
    _bar4(axes[1], v63["gate7d_full_musr_ta_n234"], "(b) Held-Out MuSR TA (n=234)", 95, cot_key="cot_512", cot_lbl="CoT-512")

    # (c) External FOLIO Val (n=204)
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
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}{extra}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
    ax.set_ylim(0, 82)
    ax.set_title("(c) Ext. FOLIO Val (n=204)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=6.2, ncol=3, loc="upper left", frameon=True)

    # (d) AutoLogic-Noisy-60 (n=60)
    _bar4(axes[3], ag["gate7c_autologic_60"], "(d) AutoLogic-Noisy-60", 108, cot_key="cot", cot_lbl="CoT")

    fig.tight_layout(w_pad=1.05)
    out = FIG_DIR / "fig7_auto_factor_graph.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig7_v63()
