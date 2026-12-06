"""Independently verify and archive TAMRO v8's official 30-scenario result."""
import json
import os
import shutil
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ESA = ROOT/'external'/'esa'
sys.path.insert(0, str(ESA))
os.chdir(ESA)
from morphing_udp import morphing_rover_UDP  # noqa

checkpoint = ROOT/'solution'/'results'/'tamro_v8_best.npy'
if not checkpoint.is_file():
    raise SystemExit('No v8 checkpoint exists. Run v8 first.')
x = np.load(checkpoint, allow_pickle=False)
udp = morphing_rover_UDP()
lo, hi = [np.asarray(z, dtype=float) for z in udp.get_bounds()]
assert x.shape == (19133,) and np.isfinite(x).all()
assert np.all(x >= lo) and np.all(x <= hi)
assert np.array_equal(x[19126:], np.rint(x[19126:]))
assert all(x[i] >= 1e-16 for i in (60, 181, 302, 423))
score = float(udp.fitness(x.tolist())[0])
print('INDEPENDENT ESA FULL FITNESS:', f'{score:.9f}')
print('Beats v7 (3.884752989):', score < 3.884752989 - 1e-7)
archive = ROOT/'solution'/'checkpoints'
archive.mkdir(parents=True, exist_ok=True)
np.save(archive/'tamro_v8_best.npy', x)
for fn in ('tamro_v8_history.csv','tamro_v8_report.json'):
    src = ROOT/'solution'/'results'/fn
    if src.is_file():
        shutil.copy2(src, archive/fn)
with (archive/'tamro_v8_verification.json').open('w', encoding='utf-8') as f:
    json.dump({'official_fitness':score,'previous_record':3.884752989,
               'improved':bool(score < 3.884752989-1e-7)}, f, indent=2)
print('Verified snapshot copied to solution/checkpoints/.')
