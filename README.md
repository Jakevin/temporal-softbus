# Temporal SoftBus

**Unified Soft-Energy Factor Graphs and Pluggable Compatibility Cartridges for Multi-Step Narrative Reasoning**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25606560.svg)](https://doi.org/10.5281/zenodo.25606560)
[![Live Static Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Pages-0072B2)](https://temporal-softbus-demo.pages.dev/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jakevin/temporal-softbus/blob/main/notebooks/TemporalSoftBus_Colab_T4_Demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-009E73.svg)](LICENSE)

> **HsuChen Lo\***, **Chen-Yang Cheng†**  
> Department of Industrial Engineering and Management, National Taipei University of Technology, Taipei, Taiwan  
> *Corresponding author: `cycheng@ntut.edu.tw`*

![Temporal SoftBus Architecture](paper/figures/fig1_architecture.png)

## Quick Access

- **Zero-Server Live Demo (English default, `?lang=zh` Traditional Chinese):** https://temporal-softbus-demo.pages.dev/
- **Free Google Colab T4 Notebook (custom multi-scene stories, novel hot-swap, team allocation):** [notebooks/TemporalSoftBus_Colab_T4_Demo.ipynb](https://colab.research.google.com/github/Jakevin/temporal-softbus/blob/main/notebooks/TemporalSoftBus_Colab_T4_Demo.ipynb)
- **Zenodo Preprint (DOI):** [https://doi.org/10.5281/zenodo.25606560](https://doi.org/10.5281/zenodo.25606560) ([`paper/TemporalSoftBus_v5_preprint.pdf`](paper/TemporalSoftBus_v5_preprint.pdf)) *(DOI reserved on draft; live once published)*
- **All 5 Exported FP16 Cartridges (`5.031 MB` total, standard `.safetensors`):** [`cartridges/`](cartridges/manifest.json)
- **Verified Experiment Summaries & ToMi Split:** [`data/results/`](data/results/) & [`data/tomi_test_200.json`](data/tomi_test_200.json)

## Key Highlights

- **Exact Polynomial-Time Soft-Energy Factor Graphs:** Replaces brittle binary symbolic interfaces with calibrated single-forward probabilities (`Soft-IR`) from frozen `1.7B–3B` SLMs fed into:
  - Temporal epistemic Viterbi DP (`O(TL²)`, decoupled physical state `x_t` & belief `b_t`)
  - Reliability-aware & conspiracy whodunits (`O(|S|²)`, latent speaker reliability `r_s` / `r_{s,t}`)
  - Relational team allocation (`O(|H||P|²)`)
- **Full `TAUR-Lab/MuSR` (`708` held-out test stories, frozen `Qwen3-1.7B`, `0.01–0.54 ms` online solve):**
  - **Object Placements (`n=240`):** **`63.8%`** vs. Direct `44.2%`, CoT `49.6%`, Hard-State `59.2%` (`p_cl < 0.0002` vs. Dir/RAG/CoT; `p_cl = 0.0368` vs. Hard)
  - **Murder Mysteries (`n=234`):** **`60.3%`** vs. Direct `51.7%`, CoT-1024 `56.8%` (`p_cl = 0.383`, parity), Hard-SAT `53.8%` (`p_cl = 0.055`). **5-Fold Disjoint Nested CV: `60.0%`**; zero-tuning `lam_uniq = 1e6` alone hits **`60.4%`** (structural uniqueness, not 16-item dev luck).
  - **Team Allocation (`n=234`):** **`69.2%`** vs. Direct `46.6%`, CoT `46.6%`, Hard-SAT `62.4%` (`SoftBus-Def` zero-tuning: `68.4%`)
  - **3-Task Mean:** **`64.4%`**
- **Zero-Shot External `ToMi` Transfer (`n=200`, 100 False-Belief + 100 True-Belief, zero tuning):**
  - `SoftBus-Cal` (MuSR-frozen): **`87.5%`** overall (**`82.0%` False-Belief** / `93.0%` True-Belief) vs. Direct `72.0%` (`52.0%` FB), CoT-320 `61.5%` (`23.0%` FB), SymbCoT-512 `64.5%` (`31.0%` FB) — faster even at `Q=1` (`663.9 ms` vs. `934.6 ms` CoT / `2,793.8 ms` SymbCoT).
- **Cross-Backbone Scaling (`OP n=120`, 30 story clusters):**
  - Zero-tuning `Llama-3.2-3B-4bit + SoftBus-Def`: **`68.3%`** (`82/120`), outperforming `Qwen3.8-27B-8bit Direct` (**`55.8%`**, `67/120`, `+12.5 pp`, `p_cl = 0.0156`).
- **3-Seed Differentiable `~1.0 MB` FP16 Cartridges vs. Feature-Matched `No-Graph + Soft-IR` Controls:**
  - Gains concentrate specifically on temporal **`OP`** (`67.6%` Hybrid vs. `45.2%` `SeqConv+Soft-IR` and `52.1%` `SoftIR-Only`, `p_cl < 0.0002`); candidly at parity on **`MM`** (`57.9%` vs. `56.4%`) and below on **`TA`** (`67.2%` vs. `73.6%` `ChoiceMLP+Soft-IR`).
- **Full-Length Novel Hot-Swap & Pretraining Contamination Audit:**
  - Compresses 56K–59K words into `275–385 KB` causal chapter cartridges (*Styles* Orig `MRR₂ = 0.929`, *Hound* `MRR₂ = 0.625`).
  - **100% Entity-Anonymizing *Styles*** (0 residual original names) collapses culprit `MRR₂` from **`0.929 -> 0.159` (`#1 -> #7`, `Hard-SAT 12/13 UNSAT`)** — directly exposing classic detective pretraining memorization.

## Pure-PyTorch Quick Start (Zero MLX Required)

```bash
pip install -r requirements.txt
pytest -q tests/
```

```python
import torch
from temporal_softbus import SceneBeliefPotential, solve_temporal_epistemic_belief
from temporal_softbus.torch_cartridges import load_cartridge

# 1. Pure-NumPy exact Viterbi DP epistemic belief tracking
locs = ["basket", "box"]
scenes = [
    SceneBeliefPotential(0, "Sally puts marble in basket.", {"basket": 0.95, "box": 0.02, "NONE": 0.03}, {"basket": 0.95, "box": 0.02, "NONE": 0.03}),
    SceneBeliefPotential(1, "Sally leaves; Anne moves marble to box.", {"basket": 0.02, "box": 0.95, "NONE": 0.03}, {"basket": 0.02, "box": 0.02, "NONE": 0.96}),
]
pred_idx, energies, traj = solve_temporal_epistemic_belief(scenes, locs)
print(locs[pred_idx], traj[-1]["phys_loc"], traj[-1]["belief_loc"])  # basket box basket

# 2. Load exported FP16 compatibility cartridge directly in PyTorch
op_cart = load_cartridge("op_temporal", "cartridges/")  # 1.004 MB FP16
gates = op_cart.gates(torch.randn(3, 2048))
```

## MLX ↔ PyTorch Numerical Parity (`tests/test_torch_mlx_parity.py`)

Verified on deterministic unit-norm batches (`B=16`, promoted to FP32). All 5 checkpoints achieve **16/16 exact argmax agreement**:

| Checkpoint | Size (MB) | Params | Outputs | Max Abs Diff | Mean Abs Diff | Argmax |
| :--- | ---: | ---: | :--- | :---: | :---: | :---: |
| `op_temporal_cartridge_fp16.safetensors` | 1.004 | 526,088 | 4-way logits | `2.15e-06` | `5.65e-07` | `16/16` |
| `op_singlepass_cartridge_fp16.safetensors` | 1.008 | 528,144 | 12-way logits | `2.38e-06` | `4.66e-07` | `16/16` |
| `mm_hybrid_cartridge_fp16.safetensors` | 1.007 | 527,629 | 10-way logits | `2.86e-06` | `5.58e-07` | `16/16` |
| `mm_singlepass_cartridge_fp16.safetensors` | 1.007 | 527,628 | 10-way logits | `1.79e-06` | `3.62e-07` | `16/16` |
| `ta_hybrid_cartridge_fp16.safetensors` | 1.005 | 526,600 | skill (3), pair (3) | `2.38e-06` | `5.22e-07` | `16/16, 16/16` |

## Repository Structure

```text
temporal-softbus/
├── temporal_softbus/     # Pure-NumPy factor-graph solvers + pure-PyTorch cartridge loaders
├── cartridges/           # All 5 exported FP16 .safetensors heads (5.031 MB) + manifest.json
├── notebooks/            # Free Colab T4 3-tab Gradio notebook (custom stories + hot-swap)
├── demo/                 # Zero-server bilingual static demo deployed to Cloudflare Pages
├── tests/                # 11 solver unit tests + MLX <-> PyTorch parity verification
├── repro/                # Full MLX reproduction scripts (v2–v5) + build_demo_bundle.py
├── data/                 # ToMi test split (200) + verified gate0–gate5 summary JSONs
└── paper/                # TemporalSoftBus_v5_preprint.pdf, exact_stats.json, figures/
```

## Honest Scope & Limitations

- **Learned cartridge gains are task-specific:** Against feature-matched `No-Graph + Soft-IR` controls, the `~1.0 MB` cartridges deliver large gains on temporal `OP` (`+22.4 pp`), but remain at parity on `MM` and slightly trail `ChoiceMLP + Soft-IR` on `TA`.
- **No claim of dominance on `MuSR MM` vs. long CoT:** `SoftBus-Cal` (`60.3%`) matches `CoT-1024` (`56.8%`, `p_cl = 0.383`); the verified advantage is exact uniqueness (`60.4%` zero-tuning) and `0.54 ms` online solve time.
- **Classic detective novel memorization:** Entity-anonymizing *Styles* collapses `MRR₂` from `0.929` to `0.159`; classic public-domain detective benchmarks should not be treated as contamination-free reasoning tests without anonymization audits.
- **Offline compilation cost:** Frozen `Qwen3-1.7B` single-forward `Soft-IR` compilation takes `1.6–7.3 s/story` on MuSR (`0.66 s/story` on ToMi); online factor-graph inference takes `0.01–0.54 ms`.

## Citation

```bibtex
@misc{lo2026temporalsoftbus,
  title={Temporal SoftBus: Unified Soft-Energy Factor Graphs and Pluggable Compatibility Cartridges for Multi-Step Narrative Reasoning},
  author={Lo, HsuChen and Cheng, Chen-Yang},
  publisher={Zenodo},
  doi={10.5281/zenodo.25606560},
  url={https://doi.org/10.5281/zenodo.25606560},
  year={2026}
}
```
