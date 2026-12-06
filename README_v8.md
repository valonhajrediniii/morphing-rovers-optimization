# TAMRO v8 — Original optimization (175-minute budget)

## What this version changes

We start from the user's own **officially verified v7 personal best**: `3.884752989`.
The optimizer exploits what was learned from v5.6/v7: changes in a single terrain mask value can affect just one ESA scenario, so selecting candidates solely on a short 12-scenario subset can miss a good update.

- **Full30 direct evaluations** of terrain-mask single-coordinate candidates (no partial screening for those).
- **Trust-region coordinate search**, logarithmic perturbation scales, and immediate local exploitation of newly successful coordinates.
- **Scenario racing** for multi-coordinate, weight and bias changes, with a hard-scenario/stratified 16-case panel, 30-case finalist testing and an exploratory wildcard.
- **Adaptive operator probabilities**, elite directional mutations, occasional discrete architecture mutations.
- Only the ESA **official `udp.fitness`** on all 30 scenarios authorizes accepting a new record; code also recomputes all 30 scenarios independently for consistency.
- Atomic state/best checkpoint saves, resumes from prior v8 state when present, Windows watchdog hard stop.

This program uses no copied third-party solution vectors. It uses the public ESA evaluation code locally and only the user's own prior checkpoint vectors.

## Installation

Extract the ZIP into the repo root (files under `solution` and project root). Do not move or overwrite `external/esa/`.

## Start

```bash
python -m py_compile solution/tamro_v8.py run_v8.py verify_v8.py
python -u run_v8.py --minutes 175 --seed 2048 --batch 22 --finalists 5 --target 1.85
```

This spends at most **175 minutes** of wall time in the runner, keeping ~5 minutes available for manual verification within 3 hours. `--minutes` never accepts more than 180.

After the run:

```bash
python verify_v8.py
```

The output is `solution/results/tamro_v8_best.npy`; `verify_v8.py` independently checks it and archives `solution/checkpoints/tamro_v8_best.npy` and a verification JSON.

## Reproducibility

Uses NumPy RNG seed `2048` by default. Resuming loads RNG and search state from `solution/results/tamro_v8_state.npz`, retaining the best known verified checkpoint. There is no need to delete old v7 artifacts. The ESA simulator and datasets must already be configured as for v7, and are **not bundled** with this package.

## Academic attribution and benchmark context

- ESA SpOC2 official rules: https://github.com/esa/SpOC2 (metaheuristic solvers + official UDP validation).
- Published comparison methods: https://github.com/japhialoo/Rovers.learn (ARS, CMA-ES, GA and others). We reviewed these at the strategy level, but this code is an independent implementation and does not use their final solution parameters.

**No guarantee:** Improving v7 or approaching 1.856 is not guaranteed in the available hardware/time budget. Report measured results only. The historic ESA 2023 competition has concluded; local 30-scenario validation is not a new leaderboard entry.
