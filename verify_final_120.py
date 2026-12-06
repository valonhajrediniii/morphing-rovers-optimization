"""Independent 30-scenario ESA check, validate bounds, and archive result."""
import os
import shutil
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ESA = ROOT / 'external' / 'esa'
sys.path.insert(0, str(ESA))
os.chdir(ESA)
from morphing_udp import morphing_rover_UDP  # noqa: E402

x_path = ROOT / 'solution' / 'results' / 'tamro_final_120_best.npy'
if not x_path.exists():
    raise SystemExit(f'Missing checkpoint: {x_path}')
x = np.load(x_path, allow_pickle=False)
udp = morphing_rover_UDP()
lo, hi = [np.asarray(a, dtype=float) for a in udp.get_bounds()]
valid = (x.shape == lo.shape and x.size == 19133 and np.isfinite(x).all()
         and np.all(x >= lo) and np.all(x <= hi)
         and np.array_equal(x[-7:], np.rint(x[-7:])))
print('ESA parameter count:', x.size)
print('Bounds/discrete valid:', bool(valid))
if not valid:
    raise SystemExit('Invalid rover chromosome')
score = float(udp.fitness(x.tolist())[0])
print('INDEPENDENT OFFICIAL FULL FITNESS:', f'{score:.9f}')
print('Improved over TAMRO v6 (3.910527945):', score < 3.910527945)
checkpoints = ROOT / 'solution' / 'checkpoints'
checkpoints.mkdir(parents=True, exist_ok=True)
np.save(checkpoints / 'tamro_final_120_best.npy', x)
for name in ('tamro_final_120_history.csv', 'tamro_final_120_report.json'):
    src = ROOT / 'solution' / 'results' / name
    if src.exists():
        shutil.copy2(src, checkpoints / name)
print('Verified artifacts copied to solution/checkpoints/')
