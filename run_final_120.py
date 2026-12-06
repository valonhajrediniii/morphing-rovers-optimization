"""Single-command bounded runner with a HARD parent watchdog (Windows compatible)."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ESA = ROOT / 'external' / 'esa'
SCRIPT = ROOT / 'solution' / 'tamro_final_120.py'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--minutes', type=float, default=115, help='Maximum wall time, capped at 120')
    p.add_argument('--seed', type=int, default=2044)
    p.add_argument('--batch', type=int, default=30)
    p.add_argument('--finalists', type=int, default=6)
    p.add_argument('--target', type=float, default=1.85)
    args = p.parse_args()
    if args.minutes <= 0 or args.minutes > 120:
        p.error('--minutes must be between 0 and 120 (recommend 115)')
    if not SCRIPT.is_file() or not (ESA / 'morphing_udp.py').exists():
        p.error('Missing solution/tamro_final_120.py or external/esa/morphing_udp.py')
    budget = args.minutes * 60
    # Stop search before watchdog, leaving time for last save and process exit.
    worker_budget = max(60, budget - 45)
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(ESA), str(ROOT / 'solution'), env.get('PYTHONPATH', '')])
    command = [sys.executable, '-u', str(SCRIPT), '--seconds', str(worker_budget),
               '--seed', str(args.seed), '--batch', str(args.batch),
               '--finalists', str(args.finalists), '--target', str(args.target)]
    print(f'FINAL ESA RUN: hard wall-time limit {args.minutes:g} minutes', flush=True)
    print('Local ESA simulator; NO external best vectors imported.', flush=True)
    start = time.monotonic()
    proc = subprocess.Popen(command, cwd=str(ESA), env=env)
    try:
        status = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        print('\nHARD TIME LIMIT HIT. Killing worker; latest verified checkpoint remains on disk.', flush=True)
        if os.name == 'nt':
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                           capture_output=True, check=False)
        else:
            proc.kill()
        proc.wait()
        status = 124
    except KeyboardInterrupt:
        print('\nManual stop requested. Asking worker to stop.', flush=True)
        # Windows terminate is immediate: best is atomically saved on every record.
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        status = 130
    print('Elapsed minutes:', round((time.monotonic()-start)/60, 2), flush=True)
    best = ROOT / 'solution' / 'results' / 'tamro_final_120_best.npy'
    print('Best checkpoint:', best, '| exists:', best.exists(), flush=True)
    return status


if __name__ == '__main__':
    sys.exit(main())
