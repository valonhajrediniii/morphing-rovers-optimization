# Morphing Rovers Optimization — ESA SpOC-2

University project for **Algorithms and Complexity**. This repository contains experiments with original metaheuristic approaches for optimizing the rover controller and terrain-adaptive morphologies in the [ESA SpOC-2 Morphing Rovers challenge](https://github.com/esa/SpOC2).

## Best verified result

**TAMRO v8: 3.881938219** (lower is better).

The archived solution contains **19,133 parameters**. Its fitness was independently re-evaluated locally with the unmodified ESA `morphing_rover_UDP().fitness()` function, across the competition's **30 scenarios**. The verification report and full experiment history are committed with the checkpoint. This is a **local, official-evaluator score**, not a claim of a new ESA leaderboard entry.

| Method / milestone | Verified fitness |
| --- | ---: |
| ESA example | 7.931893 |
| Initial baseline (GA) | 7.790642 |
| TAMRO v1 | 6.982332 |
| TAMRO v5.6 | 3.998486280 |
| TAMRO v6 | 3.910527945 |
| TAMRO v7 | 3.884752989 |
| **TAMRO v8 (best)** | **3.881938219** |

The final measured score is approximately **51.06% lower than the ESA example fitness**.

## Method

TAMRO evolved through multiple experiments. The v8 search combines:

- Adaptive local coordinate perturbations of terrain morphology masks (including trust-region steps).
- Small multi-coordinate mask patches, controller bias adjustments and sparse neural-weight mutations.
- Elite-based exploration and adaptive selection among mutation operators.
- Scenario-based screening of some candidates, with **full 30-scenario checks for promising candidates and mask single-coordinate mutations**.
- Acceptance of a new best solution **only after validation with ESA's original `udp.fitness()`**.

Earlier experiments and alternative baselines remain in the repository to document the development process; **v8 is the best submitted solution**, not `solution/main.py` / `run.py` (which execute an earlier TAMRO baseline).

## Repository guide

| Path | Purpose |
| --- | --- |
| `solution/tamro_v8.py` | Latest optimizer |
| `run_v8.py` | Run the v8 search with a wall-time limit |
| `verify_v8.py` | Independently evaluate the submitted v8 chromosome |
| `solution/checkpoints/tamro_v8_best.npy` | **Submitted best chromosome (19,133 values)** |
| `solution/checkpoints/tamro_v8_verification.json` | Archived official score |
| `solution/checkpoints/tamro_v8_history.csv` | Trial-by-trial experiment history |
| `solution/checkpoints/tamro_v8_report.json` | Run statistics |
| `README_v8.md` | Detailed notes for the v8 optimizer |
| `solution/results/` | Local generated files; intentionally ignored by Git |

## Requirements and ESA simulator setup

- Python **3.12**; Python packages used by the project include **NumPy, PyTorch, Torchvision, Matplotlib and ImageIO**. Follow any additional dependency requirements in the official ESA evaluation files.
- Download the evaluation code and associated maps/data from the [official ESA SpOC-2 repository](https://github.com/esa/SpOC2) and set them up under `external/esa/` so the paths below exist:

```text
external/esa/morphing_udp.py
external/esa/data/
```

The external ESA code and map images are **not redistributed in this repository**. The verification script uses that code unmodified and resolves its relative data paths from `external/esa`.

Example Windows / Git Bash environment setup:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install numpy torch torchvision matplotlib imageio
```

## Verify the submitted solution (recommended)

After configuring the official ESA simulator and dependencies, run from the repository root:

```bash
python verify_v8.py
```

The verifier loads the version-controlled `solution/checkpoints/tamro_v8_best.npy`, checks its length, parameter bounds and discrete coordinates, and computes the official 30-scenario fitness anew. The expected output is approximately:

```text
INDEPENDENT ESA FULL FITNESS: 3.881938219
Beats v7 (3.884752989): True
```

A fresh clone **does not require any files in `solution/results/`** for this check. Minor floating-point variation may occur on different environments. The documented score was measured on the authors' local setup.

## Rerun optimization (optional)

The submitted checkpoint can be verified without rerunning the optimization. To start or resume the v8 optimizer from the verified v7 checkpoint, configure the simulator as above and run:

```bash
python -u run_v8.py --minutes 175 --seed 2048 --batch 22 --finalists 5 --target 1.85
```

The optimizer requires the previous v7 checkpoint, searches within a **175-minute wall-clock budget**, and stores its working state in ignored `solution/results/`. Rerunning a stochastic, time-limited search is **not guaranteed to reproduce the exact same best chromosome**; the committed v8 checkpoint is the reproducible submission artifact.

## Attribution and academic context

- Official problem, data and evaluation code: [ESA SpOC-2](https://github.com/esa/SpOC2). They are external materials, not authored by this project.
- Public comparison / strategy research: [SpOC2 Morphing Rovers baseline implementations](https://github.com/japhialoo/SpOC2-Morphing-Rovers). The submitted chromosomes were not copied from third-party submissions.
- ESA's original competition dates back to **2023**. This repository reports experimental local optimization results, not an official competition ranking.

Review and follow any course-specific requirements for author credits, documentation and disclosure of AI-assisted development before submission.
