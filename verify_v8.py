"""Independently verify the committed TAMRO v8 checkpoint with the official ESA UDP."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA = ROOT / "external" / "esa"
ARCHIVE = ROOT / "solution" / "checkpoints"
COMMITTED_BEST = ARCHIVE / "tamro_v8_best.npy"
LOCAL_BEST = ROOT / "solution" / "results" / "tamro_v8_best.npy"
EXPECTED = 3.881938219
V7 = 3.884752989

if not (ESA / "morphing_udp.py").is_file():
    raise SystemExit(
        "Official ESA simulator not found: external/esa/morphing_udp.py\n"
        "Download and configure ESA SpOC-2 simulator/data first (see README.md)."
    )

# Prefer the version-controlled artifact, not a private, Git-ignored local result.
checkpoint = COMMITTED_BEST if COMMITTED_BEST.is_file() else LOCAL_BEST
if not checkpoint.is_file():
    raise SystemExit(
        "No TAMRO v8 checkpoint found in solution/checkpoints/ or solution/results/."
    )

sys.path.insert(0, str(ESA))
os.chdir(ESA)  # The ESA simulator uses relative ./data paths.
from morphing_udp import morphing_rover_UDP  # noqa: E402

x = np.load(checkpoint, allow_pickle=False)
udp = morphing_rover_UDP()
lo, hi = [np.asarray(bounds, dtype=float) for bounds in udp.get_bounds()]

if x.shape != (19133,) or not np.isfinite(x).all():
    raise SystemExit("Invalid chromosome shape or non-finite parameters.")
if np.any(x < lo) or np.any(x > hi):
    raise SystemExit("Checkpoint violates ESA parameter bounds.")
if not np.array_equal(x[19126:], np.rint(x[19126:])):
    raise SystemExit("Discrete parameters are not integer values.")
if not all(x[i] >= 1e-16 for i in (60, 181, 302, 423)):
    raise SystemExit("Required mask centers must be strictly positive.")

score = float(udp.fitness(x.tolist())[0])
print("Checkpoint:", checkpoint.relative_to(ROOT))
print("INDEPENDENT ESA FULL FITNESS:", f"{score:.9f}")
print(f"Beats v7 ({V7:.9f}):", score < V7 - 1e-7)

if not np.isfinite(score) or abs(score - EXPECTED) >= 1e-4:
    raise SystemExit(
        f"Unexpected result: expected about {EXPECTED:.9f}; observed {score:.9f}. "
        "Check that the official ESA simulator and matching data are installed."
    )

ARCHIVE.mkdir(parents=True, exist_ok=True)
if checkpoint != COMMITTED_BEST:
    np.save(COMMITTED_BEST, x, allow_pickle=False)
for filename in ("tamro_v8_history.csv", "tamro_v8_report.json"):
    src = ROOT / "solution" / "results" / filename
    if src.is_file():
        shutil.copy2(src, ARCHIVE / filename)
with (ARCHIVE / "tamro_v8_verification.json").open("w", encoding="utf-8") as f:
    json.dump(
        {"official_fitness": score, "previous_record": V7, "improved": bool(score < V7 - 1e-7)},
        f,
        indent=2,
    )
print("PASS: ESA checkpoint is valid and matches the submitted score.")
