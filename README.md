# Morphing Rovers Optimization — ESA SpOC-2

**University project — Algorithms and Complexity**  
**Submitted solution:** TAMRO v8 (Terrain-Adaptive Morphing Rover Optimization)  
**Best independently verified local ESA fitness:** **3.881938219** (lower is better)

This repository documents the development of a family of adaptive optimization methods for the **ESA SpOC-2 Morphing Rovers** problem. It contains the source code of the experiments, versioned solver runners, and the best submitted rover chromosome. The project optimizes terrain-adaptive rover behavior and neural-network parameters using the unmodified ESA evaluation function.

> **For the instructor / quick demonstration:** Set up the official ESA simulator and its data as explained below, then run `python verify_v8.py`. **There is no need to repeat the 175-minute optimization run to check the submitted result.**

## 1. Best result

| Metric | Value |
| --- | ---: |
| ESA example chromosome | 7.931893 |
| Submitted algorithm | TAMRO v8 |
| Best verified TAMRO v8 fitness | **3.881938219** |
| Relative reduction versus ESA example | **51.06%** |
| Evaluation | ESA `morphing_rover_UDP.fitness()` across 30 scenarios |
| Checkpoint included in Git | `solution/checkpoints/tamro_v8_best.npy` |
| Independent verification script | `verify_v8.py` |

The score above is a **locally reproduced score using the official ESA benchmark**, not a claim to hold the historical ESA competition leaderboard record. All comparisons use the same objective, where a **smaller fitness is better**.

## 2. Problem and chromosome

Each proposed rover configuration contains **19,133 parameters**:

| Parameter category | Count |
| --- | ---: |
| Four 11 × 11 terrain-adaptation masks | 484 |
| Neural-network biases | 146 |
| Neural-network weights | 18,496 |
| Discrete architecture / control parameters | 7 |
| **Total** | **19,133** |

The official evaluation covers **6 maps × 5 scenarios = 30 scenarios**. The optimizer must respect the ESA parameter bounds, integer-valued discrete parameters, and positivity constraints on the four mask centers. The official full evaluation, rather than a quick subset, determines whether a candidate becomes a new best solution.

## 3. Install and prepare the environment

### 3.1 Clone the student repository

```bash
git clone https://github.com/valonhajrediniii/morphing-rovers-optimization.git
cd morphing-rovers-optimization
```

### 3.2 Python dependencies

The experiments were developed on **Windows, Python 3.12**, using **Git Bash**. Create an environment in the project root:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install numpy torch torchvision imageio matplotlib pillow
```

On Linux/macOS, activate with `source .venv/bin/activate` instead. Install any *additional* packages required by your copy of the ESA reference simulator, following its upstream instructions.

### 3.3 Install the official ESA simulator and data separately

The ESA reference code and map data are **not bundled with this student repository**. Obtain them from:

- ESA SpOC-2 official repository: https://github.com/esa/SpOC2
- Competition material: the **Morphing Rovers** task in that repository.

From the official download, locate the `Morphing Rovers` task folder; copy its `morphing_udp.py` and `data/` folder into `external/esa/` in this repository. Arrange the files so the following paths exist:

```text
morphing-rovers-optimization/
├── external/
│   └── esa/
│       ├── morphing_udp.py
│       └── data/
│           ├── Map1.jpg ... Map6.jpg
│           ├── coordinates.txt
│           └── example_rover.npy
├── solution/
│   ├── tamro_v8.py
│   └── checkpoints/
│       └── tamro_v8_best.npy
├── run_v8.py
├── verify_v8.py
└── README.md
```

Preserve any other files that the official ESA simulator requires. Its data paths are relative to the simulator directory; the provided runners already execute it from `external/esa/`. The directory `external/esa/` is intentionally excluded from Git tracking.

**Check the minimum setup:**

```bash
python -c "from pathlib import Path; assert Path('external/esa/morphing_udp.py').is_file(); assert Path('solution/checkpoints/tamro_v8_best.npy').is_file(); print('Simulator and submitted checkpoint found')"
```

## 4. How to run — instructor demonstration

The easiest way to assess the submitted result is to independently evaluate the committed checkpoint. From the repository root, with the environment activated:

```bash
python verify_v8.py
```

**Expected output** (minor floating-point differences may occur):

```text
Checkpoint: solution\checkpoints\tamro_v8_best.npy
INDEPENDENT ESA FULL FITNESS: 3.881938219
Beats v7 (3.884752989): True
PASS: ESA checkpoint is valid and matches the submitted score.
```

`verify_v8.py` checks the chromosome shape, numeric validity, parameter bounds, discrete values and required mask centers, then runs the **official ESA 30-scenario fitness**. It prefers the version-controlled checkpoint in `solution/checkpoints/`, so it does not depend on an untracked training directory.

### Inspect the submitted parameter vector

```bash
python -c "import numpy as np; x=np.load('solution/checkpoints/tamro_v8_best.npy'); print('Parameters:', x.size, '| All finite:', np.isfinite(x).all())"
```

## 5. How to run the TAMRO v8 optimizer (optional)

**This is for repeating the search, not for checking the submitted score.** A fresh optimization run starts from the previous verified v7 checkpoint, `solution/checkpoints/tamro_final_120_best.npy`, which is also committed to this repository. Because the search is stochastic and depends on available computing resources, a repeat is not guaranteed to reproduce exactly the same final score.

First check the code:

```bash
python -m py_compile solution/tamro_v8.py run_v8.py verify_v8.py
```

Then start the original long experiment:

```bash
python -u run_v8.py --minutes 175 --seed 2048 --batch 22 --finalists 5 --target 1.85
```

| Option | Meaning |
| --- | --- |
| `--minutes 175` | Wall-clock limit of 175 minutes, with a watchdog |
| `--seed 2048` | NumPy random seed for the search |
| `--batch 22` | Candidate trials per batch |
| `--finalists 5` | Finalist budget for the screened operators |
| `--target 1.85` | Early-stop target, **not** the achieved score |

The experiment writes best solutions, search state, histories and reports to `solution/results/` (ignored by Git). If interrupted, its verified checkpoint remains saved; the search can resume from local state when available. **Do not delete `solution/results/` while an optimization is in progress.**

After any optimization run, verify the best checkpoint independently using `python verify_v8.py`. Note that the current verifier intentionally prefers the **submitted, committed** checkpoint; it does not automatically replace that checkpoint with a newly generated local result. New research results must be checked and deliberately promoted before submission.

## 6. Algorithms and version history

The code retains earlier experiments for methodological transparency. They are **not** necessary to demonstrate the best v8 checkpoint. Each version tried different ways of reducing the search cost and exploring the high-dimensional chromosome.

| Version | Method / lesson learned | Verified best milestone |
| --- | --- | ---: |
| ESA example | Supplied reference rover | 7.931893 |
| Baseline / GA | Initial comparison with evolutionary search | 7.790642 |
| TAMRO v1 | First terrain-adaptive optimization approach | 6.982332 |
| TAMRO v2–v3 | Quick evaluation, per-scenario analysis and exploratory refinements | Exploratory stages |
| TAMRO v4.1 | Improved local optimization | 6.698641 |
| TAMRO v4.2 | Further candidate refinement | 5.296161 |
| TAMRO v4.3 | Improved local search | 4.892287 |
| TAMRO v4.4 | Stronger local optimization starting point | 4.323457718 |
| TAMRO v5 | Hybrid search, differential steps, bias evolution and elite recombination | 4.059267521 |
| TAMRO v5.1 | Adaptive local refinement | No better verified record |
| TAMRO v5.2 | Scenario-aware quick/balanced screening | No better verified record |
| TAMRO v5.3 | Paired coordinates and adaptive trust regions | No better verified record |
| TAMRO v5.4 | Paired micro-search | No better verified record |
| TAMRO v5.5 | Active-parameter paired search / fusion | 4.007717609 |
| TAMRO v5.6 | Winner-direction line search; important terrain-mask improvement | 3.998486280 |
| TAMRO v5.7 | Winner-direction trust region | No better verified record |
| TAMRO v5.8 | Sensitivity testing around terrain mask coordinate 138 | No better verified record |
| TAMRO v5.9 | Scenario-balanced search with multiple mutation operators | No better verified record |
| TAMRO v6 | Longer-running adaptive optimization with stored checkpoints | 3.910527945 |
| TAMRO v7 | Extended adaptive optimization and independent ESA verification | 3.884752989 |
| **TAMRO v8** | Mask-focused coordinate search, scenario racing and official full evaluation | **3.881938219** |

*Scores in the milestone rows are results measured in the project's experiments. “No better verified record” means that experiment did not improve the previously established best. Exploratory versions without a recorded independently verified best are deliberately not assigned invented fitness values.*

### Why the final v8 strategy is different

- **Terrain mask coordinate search:** a single coordinate can alter a small subset of scenarios, so selected mask trials receive direct 30-scenario evaluation.
- **Scenario racing:** multi-coordinate, bias and weight mutations are screened on a representative 16-scenario panel, then finalists undergo full evaluation.
- **Adaptive exploration:** operator preferences, local step sizes, promising coordinates and elite directions guide the next proposals.
- **Strict acceptance:** only the official ESA full fitness can confirm a new personal best; subset estimates cannot establish a record.
- **Run safety:** persistent checkpoints, recoverable search state and a time-limited runner prevent losing the best known candidate.

The v8 experiment evaluated **584 candidates** and made **458 Full30 evaluations** across **27 rounds**, using approximately **173.76 minutes**. The result **3.881938219** was independently confirmed by `verify_v8.py`.

## 7. Repository structure

```text
solution/
├── tamro_*.py             # Implementations from different experiments
├── checkpoints/          # Selected verified, version-controlled rover vectors
└── results/              # Local optimizer logs/state (Git-ignored)
run*.py                   # Version-specific optimizer launchers
verify_v8.py              # Independent verification of submitted v8 result
README.md                 # Single consolidated project guide
external/esa/             # External ESA simulator/data (Git-ignored)
```

Previous experiments and checkpoints are intentionally kept in Git so the progression is inspectable; **v8 is the submitted version**.

## 8. Reproducibility and attribution

- **Evaluator:** The original ESA SpOC-2 *Morphing Rovers* simulator. Evaluation logic and datasets are not modified to obtain the reported fitness.
- **Student implementation:** The TAMRO search strategies and submitted checkpoint were developed and evaluated within this project. No third-party winning chromosome is presented as the student result.
- **External research:** Public implementations and standard metaheuristic ideas (e.g., evolutionary strategies, differential search and CMA-ES) were consulted for method comparison. The code and final parameter vector in this repository are separate from public competitor solutions.
- **Development tools:** AI assistance was used for code drafting, debugging and documentation; the reported fitness values were tested using the locally installed official ESA benchmark.
- **Licensing:** The official ESA files and datasets must be obtained from their original source and used in accordance with their terms; that is why they are not redistributed here.

### References

1. [ESA SpOC-2 official competition repository](https://github.com/esa/SpOC2)
2. [Public Morphing Rovers optimization approaches (comparison/reference)](https://github.com/japhialoo/Rovers.learn)
3. [Source repository for this student project](https://github.com/valonhajrediniii/morphing-rovers-optimization)

**Recommended grading workflow:** install the upstream ESA simulator/data, activate the Python environment, and run **`python verify_v8.py`**. This re-evaluates the committed solution without redoing the multi-hour training experiment.
