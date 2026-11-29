# When should a brain implant wake up?

**Power management for wireless intracortical brain–computer interfaces as a POMDP**

A wireless BCI implant spends most of its power on the radio and most of its day waiting. This project treats the implant's power manager as a partially observable Markov decision process: every 50 ms it chooses **SLEEP**, **LOCAL** (decode on the implant, send only the command) or **MAIN** (stream to a larger external decoder), while tracking a belief over what the user is doing. Every observation and decoding error in the evaluation is a held-out bin of a real 130-unit motor-cortex recording.

📄 [Paper (PDF)](paper/paper.pdf) · 📝 [Blog post](blog/bci-power-pomdp.html) (renders via GitHub Pages) · 📊 [Results](results/)

![Accuracy–power frontiers](figures/fig_frontier.png)

## Key results

| Usage profile | Always streaming | Adaptive (SARSOP) | Accuracy cost |
|---|---|---|---|
| Active 25% of the time | 18.3 mW | 11.6 mW (−37%) | within 5% |
| Active 6% of the time | 18.3 mW | 4.6 mW (−75%) | 8% higher error |
| Session replayed as recorded (59% active) | 18.3 mW | no gain | – |

- **The gain comes from sleeping, not from planning sophistication.** QMDP matches SARSOP (paired cost difference 0.2%, Wilcoxon p = 0.37 over 72 configurations), and a tuned threshold rule is competitive.
- **Information is worth less than the cost of looking.** Value of information computed from the SARSOP value function exceeds the immediate cost of waking on at most 3% of asleep steps, which is why QMDP loses nothing.
- **The policy fits on an implant.** A 72-node decision tree, trained with DAgger, reproduces the SARSOP policy on 96% of steps.
- **The bottleneck is onset detection.** A hindsight oracle reaches streaming-level accuracy with 3.6× less power than the best realisable policy.
- **Online planning lags.** POMCP is 10–22% worse than SARSOP at 5,000 simulations per decision.

![Belief trace](figures/fig_trace.png)

## Method in one paragraph

The hidden state combines user engagement (idle, pause, prep, active-easy, active-hard) with the device mode, giving 15 states, 3 actions and 24 observations. Observations depend on the action: asleep, the implant sees a coarse score from an 8-unit monitor; awake, it sees a full-array score plus a confidence proxy from its own decoder. The reward is

$$R(s,a) = -\mathbb{E}[\text{decoding error}] - \kappa \Pr(\text{active while asleep}) - \lambda P(m,a)$$

and sweeping $\lambda$ (error per mW) traces the accuracy–power frontier. Metrics: average power, active-control error, onset miss rate and wake latency, cost per step $J$, iso-accuracy power, agreement with SARSOP and planning time, reported as mean ± sd over rotations with paired tests. Policies compared: SARSOP, QMDP, POMCP, a distilled decision tree, threshold rules, static channel pruning, fixed modes, and a hindsight oracle. The framing follows Kochenderfer, Wheeler & Wray, *Algorithms for Decision Making* (MIT Press, 2022).

## Repository layout

```
├── src/
│   ├── paths.py         # repo-relative paths (override with BCI_RTT_FILE, SARSOP_BIN)
│   ├── data.py          # stitch NLB MC_RTT segments into continuous blocks, rebin to 50 ms
│   ├── decoders.py      # LOCAL Wiener/Kalman decoder and MAIN GRU decoder (JAX), cold-start evaluation
│   ├── pipeline.py      # per-rotation decoders, detectors, error tables, discrete observations
│   ├── pomdp.py         # energy model, HMM estimation, POMDP construction, QMDP, SARSOP wrapper
│   ├── sim.py           # trace-driven simulator (numba) and usage-profile composition
│   ├── pomcp.py         # POMCP online planner (numba)
│   ├── experiments.py   # all sweeps; writes results/*.json
│   ├── rest.py          # drift experiment
│   ├── trace.py         # belief trace for the figure
│   ├── voi.py           # value of information from the SARSOP value function
│   ├── analyze.py       # iso-accuracy summary tables
│   ├── figs.py          # blog figures
│   └── paper_figs.py    # paper figures
├── scripts/             # get_data.sh, build_sarsop.sh, reproduce.sh
├── results/             # experiment outputs (JSON) behind every number in the paper
├── figures/             # PNG + PDF figures
├── paper/               # NeurIPS-style LaTeX source, bibliography, compiled PDF
└── blog/                # self-contained blog page and its build script
```

## Reproduce

Requires Python 3.11+, a C++ compiler and `make` (for SARSOP), and optionally `pdflatex` for the paper.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
scripts/reproduce.sh
```

`reproduce.sh` downloads the recording (74 MB), builds SARSOP, runs the pipeline, and regenerates the figures, blog and paper. The JSON files in `results/` are the published results, and experiments whose JSON already exists are skipped. To recompute everything from scratch (about 5 minutes on a 2-core machine):

```bash
FRESH=1 scripts/reproduce.sh
```

SARSOP stops on a wall-clock time budget, so fresh runs differ slightly from the published numbers. Every headline result reproduces; the cells most sensitive to timing are the distilled tree's iso-accuracy point and SARSOP's sparse-profile iso-LOCAL point in Table 2 of the paper. For the full sweep:

```bash
FRESH=1 NF=4 NSTEP=60000 SARSOP_TIMEOUT=8 scripts/reproduce.sh
```

## Data

The experiments use the MC_RTT session of the [Neural Latents Benchmark](https://neurallatents.github.io/) (Pei et al., 2021): 130 sorted units from a Utah array in macaque primary motor cortex during self-paced reaching (O'Doherty et al., 2017, [Zenodo](https://doi.org/10.5281/zenodo.583331)). `scripts/get_data.sh` fetches the copy distributed with [lfads-torch](https://github.com/arsedler9/lfads-torch). Data are not redistributed in this repository.

## Limitations

These are results from a reduced sweep: one session from one animal, three train/test rotations, a 1-second SARSOP budget and eight values of λ. The models have not yet been tested across recording days; drift is simulated on real spikes. Idle periods are composed from real rest bins of an animal between reaches. The 17 mW radio figure is a nominal assumption, bracketed by a sensitivity analysis from 1 to 17 mW. See the paper's Limitations section for details.

## Citation

```bibtex
@misc{ozgursoy2026bcipomdp,
  title  = {When Should a Brain Implant Wake Up? Power Management for Wireless Intracortical BCIs as a POMDP},
  author = {Ozgursoy, Selin},
  year   = {2026},
  note   = {https://github.com/<your-username>/bci-power-pomdp}
}
```

## Acknowledgements

SARSOP solver from [AdaCompNUS/sarsop](https://github.com/AdaCompNUS/sarsop). Data from the Neural Latents Benchmark and the Sabes lab. Paper template adapted from the NeurIPS style files.
