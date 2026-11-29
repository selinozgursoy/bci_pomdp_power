# Belief-Based Power Management for Wireless Intracortical Brain–Computer Interfaces

**Author:** Selin Ozgursoy (`selinoz@stanford.edu`)  
**Course:** AA228/CS238 — Decision Making Under Uncertainty, Stanford University  

---

## Overview

Wireless intracortical brain–computer interfaces (BCIs) are tightly constrained by battery capacity and cortical tissue heating limits ($\approx 80\text{ mW/cm}^2$). Streaming neural features to an external decoder maximizes decoding accuracy, but the wireless radio dominates implant power ($\approx 17\text{ mW}$ for a 96-channel array). Conversely, on-implant decoding cuts power by an order of magnitude at the cost of lower decoding accuracy.

This repository formulates dynamic BCI power management as a **15-state Partially Observable Markov Decision Process (POMDP)** that selects every $\Delta t = 50\text{ ms}$ among three operating modes—`SLEEP`, `LOCAL`, and `MAIN`—under uncertainty about user motor engagement and local decoder reliability. All experiments are evaluated via **trace-driven replay on real macaque M1 recordings** from the Neural Latents Benchmark (`MC_RTT`).

### Key Findings
- **37% Power Reduction under Intermittent Use:** Offline SARSOP ($11.57\text{ mW}$) and QMDP ($11.34\text{ mW}$) cut average implant power by **36.7–37.9%** relative to `Always-MAIN` ($18.26\text{ mW}$) within a $+5\%$ active-control error budget, outperforming a 280-rule threshold baseline ($14.02\text{ mW}$). Relative to `Always-LOCAL` ($1.31\text{ mW}$), they cut power by **36.3%** ($0.83\text{ mW}$).
- **Why QMDP Matches SARSOP (Value of Information Analysis):** Once front-end wake power, cold-start decoder transients, and rest jitter are included in the one-step *look cost*, waking purely to gather information pays off in **$<3\%$ of asleep steps**, explaining why QMDP is near-optimal.
- **Hardware-Ready Policy Distillation:** DAgger-distilled depth-6 decision trees (**71.6 nodes** on average vs. 242.7 SARSOP $\alpha$-vectors) replicate **95.5%** of SARSOP actions with negligible objective loss, enabling microwatt on-implant execution.
- **Monitor & Robustness Insights:** Under sparse use, a **2-unit sleep monitor** ($\text{AUC}=0.735$) minimizes total cost $J$ ($0.0717$) over 8-unit ($0.0751$) and 32-unit ($0.0803$) monitors because always-on front-end power dominates during long idle stretches. Policies degrade by only $3.0\text{--}4.1\%$ under $5\text{--}6\times$ usage-profile misspecification.

---

## Method & POMDP Architecture

| Component | Specification |
|:---|:---|
| **Dataset** | Neural Latents Benchmark `MC_RTT` (130 sorted M1 units, macaque reaching), stitched via exact 40-bin forward-tail matching and rebinned to $\Delta t = 50\text{ ms}$. |
| **State Space ($\vert\mathcal{S}\vert = 15$)** | $s_t = (g_t, m_{t-1})$: 5 engagement/difficulty states (`idle`, `pause`, `prep`, `active-easy`, `active-hard`) $\times$ 3 previous modes (`SLEEP`, `LOCAL`, `MAIN`). |
| **Action Space ($\vert\mathcal{A}\vert = 3$)** | `SLEEP` ($0.18\text{ mW}$, 8-ch monitor), `LOCAL` ($1.31\text{ mW}$, 4-tap Ridge Wiener), `MAIN` ($18.26\text{ mW}$, 96-unit external GRU). |
| **Switching Overhead** | Waking from `SLEEP` pays $0.88\text{ mW}$ front-end settling; entering `MAIN` pays $17.0\text{ mW}$ radio link setup. |
| **Observation Space ($\vert\mathcal{O}\vert = 24$)** | `SLEEP`: 6 quantized 8-unit monitor bins. Awake (`LOCAL`/`MAIN`): 6 full-array engagement bins $\times$ 3 local-decoder difficulty bins ($18$ symbols). |
| **Objective** | $J = \bar{e}_{\text{all}} + \kappa\,\text{Pr}(\text{active}_t \land m_{t-1}=\text{SLEEP}) + \lambda\,\bar{P}$ ($\gamma = 0.97$, $\kappa = 1.0$). |
| **Solvers & Baselines** | Offline **SARSOP**, **QMDP**, online **POMCP** ($100\text{--}5{,}000$ sims/step), **DAgger** depth-6 decision tree, **Hindsight Oracle**, static channel pruning, and 280 threshold rules. |

---

## Summary of Main Results

Minimum average power (mW) required to stay within $+5\%$ of fixed-mode active-control error (3-fold mean $\pm$ SD):

| Usage Profile / Target | Always-Fixed | Best Rule (Test Pareto) | QMDP | SARSOP | Hindsight Oracle |
|:---|:---|:---|:---|:---|:---|
| **Native** (59% active) / `MAIN` | 18.27 | $17.44 \pm 0.25$ | $16.49 \pm 2.34$ | $18.20 \pm 0.05$ | $7.48 \pm 0.42$ |
| **Native** (59% active) / `LOCAL` | 1.31 | $0.98 \pm 0.08$ | $1.27 \pm 0.06$ | $1.29 \pm 0.03$ | $1.02 \pm 0.03$ |
| **Intermittent** (25% active) / `MAIN` | 18.26 | $14.02 \pm 0.76$ | $11.34 \pm 1.62$ | $11.57 \pm 2.20$ | $3.23 \pm 0.20$ |
| **Intermittent** (25% active) / `LOCAL` | 1.31 | $0.74 \pm 0.10$ | $0.83 \pm 0.03$ | $0.83 \pm 0.03$ | $0.54 \pm 0.01$ |
| **Sparse** (6% active) / `MAIN` | 18.26 | $10.39 \pm 1.71$ | N/R | N/R | $0.97 \pm 0.27$ |
| **Sparse** (6% active) / `LOCAL` | 1.31 | $0.54 \pm 0.04$ | $0.69 \pm 0.21$ | $1.32 \pm 0.72$ | $0.27 \pm 0.03$ |

---

## Repository Structure

```text
bci_pomdp_power/
├── README.md                  # Project overview, results, and reproducibility guide
├── requirements.txt           # Python dependencies
├── .gitignore                 # Ignores cache, raw .h5 data, and LaTeX build artifacts
├── paper/
│   ├── paper.tex              # NeurIPS-formatted conference paper
│   └── figures/               # Publication-ready vector PDF figures (fig1..fig6)
├── results/                   # Saved experimental outputs (.json) for reproducibility
│   ├── main.json              # Main accuracy-power frontier sweep across profiles & lambda
│   ├── numbers.json           # Aggregated statistics used in paper tables & figures
│   ├── summary.json           # Minimum power within +5% active-error budgets
│   ├── voi.json               # Value of Information vs. look cost curves
│   ├── drift.json             # Recording drift (gain + dropout) stress test
│   ├── energy.json            # Radio power scaling (1, 3, 17 mW)
│   ├── misspec.json           # Usage-profile misspecification stress test
│   ├── monitor.json           # Sleep monitor size sweep (1, 2, 8, 32 units)
│   └── pomcp.json             # Online POMCP scaling (100, 1000, 5000 sims/step)
└── src/
    ├── paths.py               # Environment-configurable paths for data, SARSOP, results
    ├── data.py                # NLB MC_RTT loader, forward-tail stitching, 50 ms rebinning
    ├── decoders.py            # Windowed GRU decoder (MAIN) + cold-start age evaluation
    ├── pipeline.py            # Per-fold Wiener (LOCAL), GRU (MAIN), detectors, discretization
    ├── pomdp.py               # 15-state POMDP builder, Energy model, QMDP & SARSOP wrappers
    ├── sim.py                 # Numba-accelerated trace-driven simulator & usage profile composer
    ├── pomcp.py               # Online POMCP planner (UCB1 + MDP leaf evaluation)
    ├── voi.py                 # Explicit Value of Information & full one-step look cost analysis
    ├── experiments.py         # Full experiment runner (baselines, main, pomcp, monitor, etc.)
    ├── rest.py                # In-process recording drift runner
    ├── trace.py               # Episode belief-trace recorder
    ├── analyze.py             # Summary table & budget-power analyzer
    ├── figs.py                # Full figure & numbers.json generator
    └── paper_figs.py          # Compact conference-paper figure generator
```

---

## Quick Start & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/selinozgursoy/bci_pomdp_power.git
cd bci_pomdp_power
pip install -r requirements.txt
```

### 2. External Dependencies (For Re-Running from Raw Data)
1. **NLB `MC_RTT` dataset:** Place `mc_rtt-05ms-val.h5` in `data/` or set `BCI_RTT_FILE`.
2. **SARSOP (`pomdpsol`):** Compile [APPL/SARSOP](https://github.com/AdaCompNUS/sarsop) and set `SARSOP_BIN`.

```bash
export BCI_RTT_FILE=/path/to/mc_rtt-05ms-val.h5
export SARSOP_BIN=/path/to/sarsop/src/pomdpsol
```

### 3. Running Experiments
```bash
# Run full suite (4 folds, 15s SARSOP timeout by default)
python src/experiments.py all

# Or run individual experiments
python src/experiments.py baselines main
python src/rest.py         # Recording drift sweep
python src/voi.py          # Value of Information analysis
python src/analyze.py      # Compute summary.json and print tables
```

### 4. Compiling the Paper
Upload `paper/paper.tex` and `paper/figures/` to Overleaf (with `neurips_2024.sty`) or compile locally with `pdflatex`.

---

## Citation
If you use this code or build upon this work, please cite:
```bibtex
@misc{ozgursoy2026bcipomdp,
  title  = {Belief-Based Power Management for Wireless Intracortical Brain--Computer Interfaces},
  author = {Ozgursoy, Selin},
  year   = {2026},
  note   = {AA228/CS238 Final Project, Stanford University},
  url    = {https://github.com/selinozgursoy/bci_pomdp_power}
}
```
