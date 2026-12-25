#!/usr/bin/env python3
"""Generate publication-grade 4-panel fig7_auto_factor_graph for TemporalSoftBus v6.5.

Panel (a) now uses the COMPLETE official 250-item BBH `logical_deduction_five_objects`
benchmark (`gate7_bbh250_official.json`). All four panels use uniform untruncated
CoT-512 baselines and single-rounded `100.0 * correct / n` bar labels.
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


def _exact_acc_pct(entry: dict, n: int) -> float:
    return 100.0 * float(entry["correct"]) / float(n)


def plot_fig7_v65() -> None:
    ag = json.loads((RES_DIR / "gate7_auto_graph.json").read_text())
    ext = json.loads((RES_DIR / "gate7_auto_graph_external.json").read_text())
    v63 = json.loads((RES_DIR / "gate7_ta234_and_bbh150.json").read_text())
    bbh250 = json.loads((RES_DIR / "gate7_bbh250_official.json").read_text())
    c512 = json.loads((RES_DIR / "gate7_cot512_al_folio.json").read_text())

    fo_b = {t: dict(ext["gate7e_folio_val_n204"][t]) for t in ("qwen17b", "llama3b")}
    al_b = {t: dict(ag["gate7c_autologic_60"][t]) for t in ("qwen17b", "llama3b")}
    for t in ("qwen17b", "llama3b"):
        fo_b[t]["cot_512"] = c512["folio_val_204_cot_512"][t]
        al_b[t]["cot_512"] = c512["autologic_noisy_60_cot_512"][t]

    fig, axes = plt.subplots(
        1, 4, figsize=(16.2, 4.4), dpi=300,
        gridspec_kw={"width_ratios": [1.05, 1.05, 1.24, 1.05]},
    )
    b_tags = [("qwen17b", "1.7B"), ("llama3b", "3B")]
    x = np.arange(2)

    def _bar4(ax, data, title, ylim):
        bw = 0.19
        for mi, (mk, ml, col) in enumerate([
            ("direct", "Direct", OI_GRAY),
            ("cot_512", "CoT-512", OI_SKY),
            ("auto_hardsat", "HardSAT", OI_VERM),
            ("auto_softbus", "SoftBus", OI_BLUE),
        ]):
            ys = [_exact_acc_pct(data[t][mk], data[t]["n"]) for t, _ in b_tags]
            pos = x + (mi - 1.5) * bw
            bars = ax.bar(pos, ys, width=bw * 0.92, color=col, label=ml)
            for bi, (b, v) in enumerate(zip(bars, ys)):
                tkey = b_tags[bi][0]
                u_pct = 100.0 * data[tkey]["auto_hard_unsat_count"] / data[tkey]["n"]
                extra = f"\n{u_pct:.0f}%U" if mk == "auto_hardsat" else ""
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}{extra}",
                    ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
        ax.set_ylim(0, ylim)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=6.3, ncol=2, loc="upper left", frameon=True)

    _bar4(axes[0], bbh250["gate7f_ext_bbh_ld5_n250"], "(a) Ext. BBH LD-5 (n=250)", 98)
    axes[0].set_ylabel("Accuracy (%)")
    _bar4(axes[1], v63["gate7d_full_musr_ta_n234"], "(b) Held-Out MuSR TA (n=234)", 95)

    ax = axes[2]
    bw = 0.155
    for mi, (mk, ml, col) in enumerate([
        ("direct", "Dir", OI_GRAY),
        ("cot_512", "CoT-512", OI_SKY),
        ("auto_hardsat_unanimity", "Hard-U", OI_VERM),
        ("auto_hard_k3", "Hard-K3", OI_AMBER),
        ("auto_softbus", "Soft-K3", OI_BLUE),
    ]):
        ys = [_exact_acc_pct(fo_b[t][mk], fo_b[t]["n"]) for t, _ in b_tags]
        pos = x + (mi - 2.0) * bw
        bars = ax.bar(pos, ys, width=bw * 0.92, color=col, label=ml)
        for bi, (b, v) in enumerate(zip(bars, ys)):
            tkey = b_tags[bi][0]
            u_pct = 100.0 * fo_b[tkey]["auto_hard_unsat_count"] / fo_b[tkey]["n"]
            extra = f"\n{u_pct:.0f}%U" if mk == "auto_hardsat_unanimity" else ""
            ax.text(
                b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}{extra}",
                ha="center", va="bottom", fontsize=5.3, fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in b_tags], fontweight="bold")
    ax.set_ylim(0, 88)
    ax.set_title("(c) Ext. FOLIO Val (n=204)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=6.1, ncol=3, loc="upper left", frameon=True)

    _bar4(axes[3], al_b, "(d) AutoLogic-Noisy-60", 112)

    fig.tight_layout(w_pad=1.05)
    out = FIG_DIR / "fig7_auto_factor_graph.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig7_v65()
