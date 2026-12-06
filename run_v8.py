"""Run TAMRO v8 with a parent-process hard wall-clock watchdog (Windows/Linux)."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ESA = ROOT / 'external' / 'esa'
SCRIPT = ROOT / 'solution' / 'tamro_v8.py'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--minutes', type=float, default=175)
    p.add_argument('--seed', type=int, default=2048)
    p.add_argument('--batch', type=int, default=22)
    p.add_argument('--finalists', type=int, default=5)
    p.add_argument('--target', type=float, default=1.85)
    a = p.parse_args()
    if not 0 < a.minutes <= 180:
        p.error('Wall clock must be >0 and <=180 minutes.')
    if not SCRIPT.exists() or not (ESA / 'morphing_udp.py').exists():
        p.error('TAMRO v8 or local ESA simulator missing.')
    budget = a.minutes*60
    # Reserve time for shutdown before parent watchdog hard deadline.
    worker_budget = max(.1, budget-40)
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(ESA), str(ROOT/'solution'), env.get('PYTHONPATH','')])
    cmd = [sys.executable, '-u', str(SCRIPT), '--seconds', str(worker_budget),
           '--seed', str(a.seed), '--batch', str(a.batch),
           '--finalists', str(a.finalists), '--target', str(a.target)]
    print(f'TAMRO v8: max {a.minutes:g} minutes wall clock, verified incumbent only', flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=str(ESA), env=env)
    try:
        ret = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        print('HARD WATCHDOG: time budget reached; terminating worker.', flush=True)
        if os.name == 'nt':
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                           capture_output=True, check=False)
        else:
            proc.kill()
        proc.wait()
        ret = 124
    except KeyboardInterrupt:
        print('Interrupted by user; saved best remains on disk.', flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
        ret = 130
    best = ROOT / 'solution' / 'results' / 'tamro_v8_best.npy'
    print(f'Elapsed minutes: {(time.monotonic()-t0)/60:.2f}', flush=True)
    print(f'Checkpoint exists: {best.exists()} | {best}', flush=True)
    return ret


if __name__ == '__main__':
    sys.exit(main())
