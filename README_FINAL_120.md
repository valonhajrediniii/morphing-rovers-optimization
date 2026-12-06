# TAMRO Final 120 — independent last-attempt optimizer

This code searches *only* from the repository owner's existing TAMRO v6 checkpoint. It does not copy third-party chromosomes. External ESA benchmark results, including the public best 1.856, are cited as context and are **not** a claim that this optimizer matches them.

## Requirements

- The repository's `external/esa/morphing_udp.py` and matching `external/esa/data/` are set up locally exactly as in earlier experiments.
- Python 3.12 virtual environment with NumPy, PyTorch, Torchvision, ImageIO and Matplotlib already working.
- Valid 19,133-parameter `solution/results/tamro_v6_best.npy` or `solution/checkpoints/tamro_v6_best.npy`.
- Run from the project root.

## Hard time limit

```bash
python -u run_final_120.py --minutes 115 --seed 2044 --batch 30 --finalists 6 --target 1.85
```

The watchdog limits the child process to **115 minutes** of wall time including Python startup, simulations, and checkpointing. This is inside the requested maximum of 120 minutes. The worker also stops voluntarily before that limit. On Windows, `taskkill /T /F` is used if a worker overruns; latest verified checkpoint is saved atomically before the next evaluation.

## Method

Original adaptive mixture of paired local coordinate probes, small terrain mask patches, small neural bias groups, sparse / block weight perturbations, elite differential directions, mixed fusion, low-dimensional random subspace probes, and occasional discrete architecture steps. Operator selection uses successes / attempts and its scales adapt after stagnant rounds. Partial scenarios (12 then 22 then cached 30) are only for screening. **A candidate only becomes the new best after `udp.fitness` confirms the 30-scenario score**, not merely because a surrogate or partial score improves.

## Output

- `solution/results/tamro_final_120_best.npy` — latest independently verified best candidate
- `solution/results/tamro_final_120_state.npz` — resume information (private/local)
- `solution/results/tamro_final_120_history.csv` — trials and evaluation scores
- `solution/results/tamro_final_120_report.json` — summary

The `solution/results` directory should stay in `.gitignore`. To submit a verified artifact, copy the final `.npy` to `solution/checkpoints` and selectively commit it with source and log.

## Important caveats

- An improvement is **not guaranteed**, and the 1.856 leaderboard champion was found under unknown computational resources. This is not a promise to beat it in 115 minutes.
- ESA's 2023 competition has concluded; do not claim a new official contest ranking from a local fitness measurement.
- The public baseline repository at https://github.com/japhialoo/SpOC2-Morphing-Rovers provides external comparisons. Credit it if used in research; never present its solutions as original student-produced vectors.
