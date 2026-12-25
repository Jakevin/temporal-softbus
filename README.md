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
- **Zenodo Preprint (DOI):** [https://doi.org/10.5281/zenodo.25606560](https://doi.org/10.5281/zenodo.25606560) ([`paper/TemporalSoftBus_v6_7_preprint.pdf`](paper/TemporalSoftBus_v6_7_preprint.pdf) · latest v6.7; v5 draft DOI reserved)
- **All 5 Exported FP16 Cartridges (`5.031 MiB`):** [`cartridges/`](cartridges/manifest.json) &nbsp;|&nbsp; **Real Bit-Packed 2-Bit Cartridges (`753.16 KiB`, `6.84×` lossless):** [`cartridges_q2/`](cartridges_q2/manifest.json)
- **Contamination-Free Benchmarks:** [`data/clean_whodunit_8x12.json`](data/clean_whodunit_8x12.json) &nbsp;|&nbsp; [`data/auto_logic_60.json`](data/auto_logic_60.json) (`AutoLogic-Noisy-60`)
- **Unified Soft-Factor Graph DSL (`Auto-SoftBus`):** [`temporal_softbus/auto_graph.py`](temporal_softbus/auto_graph.py) (stdlib-only universal min-plus solver, zero task-specific code)
- **Verified Experiment Summaries & ToMi Split:** [`data/results/`](data/results/) (`gate0`–`gate7`) & [`data/tomi_test_200.json`](data/tomi_test_200.json)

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
  - Gains concentrate specifically on temporal **`OP`** (`67.7%` Hybrid vs. `45.6%` `SeqConv+Soft-IR` and `52.7%` `SoftIR-Only`, `p_cl < 0.0002`); candidly at parity on **`MM`** (`58.0%` vs. `56.9%`) and below on **`TA`** (`68.0%` vs. `73.3%` `ChoiceMLP+Soft-IR`).
- **Full-Length Novel Hot-Swap, Anonymization Decomposition & `CleanWhodunit-8×12`:**
  - Compresses 56K–59K words into `275–385 KB` causal chapter cartridges (*Styles* Orig `MRR₂ = 0.929`, *Hound* `MRR₂ = 0.625`).
  - **100% Entity-Anonymizing *Styles*** drops `MRR₂` `0.929 → 0.159` (`#1 → #7`), while adding deterministic coreference + 2-sentence rolling context rescues **`MRR₂ = 0.786` (`#2`)** — decomposing `~81%` window truncation vs. `~19%` residual memorization.
  - **`CleanWhodunit-8×12`** (8 fictional 12-ch, 6-suspect mysteries, `21.2 KB/book`, 0% memorization): **`SoftBus MRR₂ = 0.729`** (mean final rank `1.38`, Top-1 `62.5%`, `No-Lie` Top-1 `75.0%` at `MRR₂ = 0.707`) vs. `Mention-Frequency` (`0.0%`, `0.333`) and `Hard-SAT` (`0.0%`, `0.247`).
- **Gate 6 — Lossless 2-Bit Cartridges, Prefix-KV Speedup & Structural Prior Boundary:**
  - **Real bit-packed 2-bit cartridges (`uint8`, 4 codes/byte):** `5,151.85 KB` FP16 → **`753.16 KB`** (`6.84×`, **`148.5–152.5 KB`** each, `4.74–5.18 ms` CPU load+unpack+forward) with **100.0% FP16 prediction agreement** on `OP` (`67.3%`) / `MM` (`57.9%`) Hybrid and **99.9%** on `TA` (`67.9%` vs. `67.7%`).
  - **Exact Shared-Prefix KV-Cache compile speedup (`Qwen3-1.7B`):** **`2.12×` `OP`** (`2,043 → 965 ms`), **`2.13×` `MM`** (`5,457 → 2,566 ms`), **`5.39×` `TA`** (`3,905 → 725 ms`), `median Δp <= 4e-5`, `98.4–99.1%` argmax parity.
  - **Structural prior boundary:** At `n_train = 16`, 2-bit `OP Hybrid` leads No-Graph+Soft-IR **`66.7% vs. 42.2% (+24.5 pp)`** and role-conditioned `TA` leads **`66.7% vs. 44.1% (+22.6 pp)`**; on variable-scale OOD, factor graphs lead fixed-arity ceilings by **`+35.4 pp`** (`TA P=6, H=6`: `87.5% vs. 52.1%`) and **`+29.2 pp`** (`MM S=6`: `60.5% vs. 31.3%`).

- **Gate 8 (`v6.6`) — *Styles* Pretraining Memorization, Name-Prior Centering & Strict Local-Fact Prompt Audit (Appendix C, Table 10):**
  - Subtracting zero-story per-suspect name-only priors drops **Original *Styles*** from `MRR₂ = 0.929 (#1)` to **`0.381 (#3)`** (removing a `+3.63` nat `Opportunity` prior on *Alfred*) while rescuing **Anonymized *Styles*** from `0.159 (#7)` to **`0.714 (#2)`** (removing a `−4.38` nat `Means` skew against *Martin*).
  - **Strict literal-fact prompting** (zero oracle coreference, zero rolling context) collapses innocent false-positive saturation (`Means` `0.690 → 0.222`, `Motive` `0.915 → 0.209`, `Hard-SAT` UNSAT `12 → 0`) and recovers **`MRR₂ = 0.691 (#3)`** — and **`0.857 (#2, 9/13 ch. at #1)`** with name-prior centering (plateauing at `#2–#3` without cross-scene coreference).
- **Gate 7 (`v6.5`) — Auto-Compiled Soft-Factor Graphs (`Auto-SoftBus`), Official BBH-250 & Uniform `CoT-512`:**
  - Replaces per-task solver code beyond selecting one of **5 reusable IR families** (`temporal_epistemic`, `whodunit_mmo`, `auto_dsl`/`auto_requires`, `kleene3_conjunction`, `permutation_order`) inside one stdlib-only universal min-plus solver (`temporal_softbus/auto_graph.py`, `< 1e-12` parity with all legacy solvers).
  - **Official External `BBH logical_deduction_five_objects` (`n=250`, zero subsampling, SHA-256 `d2df3139...fa8f`):** `Qwen3-1.7B` **`54.0%`** vs. Direct `38.8%` (`p=0.0006`), HardSAT `45.6%` (`40%U`, `p=0.0008`), CoT-512 `52.8%` (`p=0.8482`, `2.42×` faster); `Llama-3.2-3B` **`58.0%`** vs. Direct `40.4%` (`p<10⁻⁴`), HardSAT `50.8%` (`18%U`, `19–1`, `p<10⁻⁴`), **CoT-512 `45.2%` (`p=0.0027`)**.
  - **Full Held-Out `MuSR TA` (`n=234`, `auto_requires`):** `Qwen3-1.7B` `48.7%` vs. HardSAT `28.6%` (`p<10⁻⁴`); `Llama-3.2-3B` **`61.5%`** vs. Direct `46.2%` (`p=0.0013`), CoT-512 `37.2%` (`p<10⁻⁴`), HardSAT `32.9%` (`p<10⁻⁴`).
  - **External `FOLIO` (`n=204`, `kleene3_conjunction`):** `1.7B` `37.7%` (`77/204`) vs. CoT-512 `64.2%`; `3B` `38.2%` vs. CoT-512 `49.5%` (candid multi-hop FOL boundary; `3B` null-shift collapse disclosed).
  - **Matched `n=60` slices (`16..75`):** `TA 3B` `63.3%` vs. `75.0%` hand-crafted (`-11.7 pp`); `MM 1.7B` `50.0%` vs. `63.3%` (`-13.3 pp`); `MM 3B` `56.7%` vs. `53.3%` (`+3.3 pp`).
  - **Unseen 4th task `AutoLogic-Noisy-60`:** `Qwen3-1.7B` **`48.3%` vs. `23.3%` Auto-HardSAT** (`92%` UNSAT, **`+25.0 pp`, `p<10⁻⁴`**); `Llama-3.2-3B` **`71.7%` vs. `35.0%` Auto-HardSAT** (`77%` UNSAT, **`+36.7 pp`, `p<10⁻⁴`**, matching `CoT-512` `73.3%`).

![Gate 6 2-Bit Quantization](paper/figures/fig5_cartridge_2bit_quant.png)
![Gate 6 Shortcomings Closure](paper/figures/fig6_shortcomings_closure.png)
![Gate 7 Auto-SoftBus](paper/figures/fig7_auto_factor_graph.png)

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

# 2. Load exported FP16 (1.00 MB) OR real bit-packed 2-bit (148 KB, 6.84x lossless!) cartridge in PyTorch
op_cart = load_cartridge("op_temporal", "cartridges/")  # 1.004 MB FP16
from temporal_softbus.quant2bit import load_q2_cartridge
op_q2 = load_q2_cartridge("op_temporal", "cartridges_q2/")  # 148.45 KB Q2 uint8!
gates = op_q2.gates(torch.randn(3, 2048))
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
├── temporal_softbus/     # Stdlib-only factor-graph solvers, auto_graph.py DSL, quant2bit.py, PyTorch loaders
├── cartridges/           # All 5 exported FP16 .safetensors heads (5.031 MiB) + manifest.json
├── cartridges_q2/        # All 5 bit-packed 2-bit uint8 cartridges (753.16 KiB, 6.84x) + manifest.json
├── notebooks/            # Free Colab T4 3-tab Gradio notebook (custom stories + hot-swap)
├── demo/                 # Zero-server bilingual static demo deployed to Cloudflare Pages
├── tests/                # 22 pytest checks (11 solver, 5 quant2bit incl. Q2 manifest, 5 auto_graph, 1 shape/load)
├── repro/                # Portable MLX reproduction scripts (v2–v7) + build_demo_bundle.py + plot_v6_5_figures.py
├── data/                 # ToMi (200), BBH-250 (official), FOLIO (204), CleanWhodunit-8x12, AutoLogic-Noisy-60, gate0–gate7 JSONs
└── paper/                # TemporalSoftBus_v6_7_preprint.pdf, exact_stats.json, figures/ (fig1–fig7)
```

*Note: Live MLX ↔ PyTorch parity (`tests/test_torch_mlx_parity.py --dump-mlx` / `--compare-mlx`) requires an Apple Silicon MLX environment and runs via CLI; default `pytest -q tests/` verifies pure-PyTorch shapes, committed `cartridges_q2/` SHA-256 integrity, exact `auto_graph` parity, and all solvers with zero MLX dependency.*

## Honest Scope & Limitations

- **Learned cartridge gains are task-specific:** Against feature-matched `No-Graph + Soft-IR` controls, the `~1.0 MiB` cartridges deliver large gains on temporal `OP` (`+22.4 pp`), but remain at parity on `MM` and slightly trail `ChoiceMLP + Soft-IR` on `TA`.
- **No claim of dominance on `MuSR MM` vs. long CoT:** `SoftBus-Cal` (`60.3%`) matches `CoT-1024` (`56.8%`, `p_cl = 0.383`); the verified advantage is exact uniqueness (`60.4%` zero-tuning) and `0.55 ms` online solve time.
- **Classic detective novel memorization:** Entity-anonymizing *Styles* collapses `MRR₂` from `0.929` to `0.159`; classic public-domain detective benchmarks should not be treated as contamination-free reasoning tests without anonymization audits.
- **Offline compilation cost:** Frozen `Qwen3-1.7B` single-forward `Soft-IR` compilation averages `1.62 s/question` (`6.49 s/4q story`) on `OP`, `7.31 s/story` on `MM`, and `4.27 s/story` on `TA` (`0.66 s/story` on `ToMi`); exact shared-prefix KV caching accelerates compile `2.12×–5.39×`, and online factor-graph inference takes `0.01–0.55 ms`.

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
