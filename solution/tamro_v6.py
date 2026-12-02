"""TAMRO v6: long-run, restartable, scenario-aware paired hybrid search.

Independent optimization code. Uses ESA SpOC-2 official 30-scenario fitness
for all record decisions. Partial scores only shortlist candidates.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from morphing_udp import Rover, morphing_rover_UDP

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "solution" / "results"
STATE = RESULTS / "tamro_v6_state.npz"
BEST = RESULTS / "tamro_v6_best.npy"
HISTORY = RESULTS / "tamro_v6_history.csv"
ALL = [(m, s) for m in range(6) for s in range(5)]
MASK_END, BIAS_END, WEIGHT_END = 484, 630, 19126
CENTERS = (60, 181, 302, 423)
OPS = ("MASK_COORD", "MASK_PATCH", "MASK_MODE", "BIAS_COORD", "BIAS_GROUP",
       "WEIGHT_SPARSE", "WEIGHT_BLOCK", "FUSION", "ELITE_DIRECTION")
START_SCALES = [0.0005, 0.009, 0.010, 0.012, 0.025, 0.015, 0.020, 0.009, 0.12]
FIELDS = ("round", "trial", "operator", "step", "quick", "balanced", "full", "improved", "best_full")


def valid(x, lower, upper):
    return (x.shape == lower.shape and x.size == 19133 and
            np.isfinite(x).all() and np.all(x >= lower) and np.all(x <= upper) and
            np.array_equal(x[WEIGHT_END:], np.rint(x[WEIGHT_END:])))


def repair(x, lower, upper):
    x = np.clip(x, lower, upper)
    x[WEIGHT_END:] = np.rint(x[WEIGHT_END:])
    for j in CENTERS:
        x[j] = max(float(x[j]), 1e-16)
    return x


def evaluate_cases(udp, x, cases, cache=None):
    cache = {} if cache is None else cache
    missing = [case for case in cases if case not in cache]
    if missing:
        rover = Rover(x.tolist())
        for m, s in missing:
            p, q = udp.run_single_scenario(rover, m, s)
            cache[(m, s)] = float((1.0 + p) * q)
    return float(np.mean([cache[k] for k in cases])), cache


def find_seed():
    locations = [
        RESULTS / 'tamro_v5_6_best.npy',
        ROOT / 'solution' / 'checkpoints' / 'tamro_v5_6_best.npy',
    ]
    for p in locations:
        if p.is_file():
            return np.load(p).astype(np.float64), p
    raise FileNotFoundError('Missing TAMRO v5.6 verified seed chromosome')


def seed_elites(best, lo, hi):
    pool = [best.copy()]
    for suffix in ("v5_5", "v5", "v4_4"):
        for folder in (RESULTS, ROOT / 'solution' / 'checkpoints'):
            p = folder / f'tamro_{suffix}_best.npy'
            if p.is_file():
                x = np.load(p).astype(float)
                if valid(x, lo, hi) and not any(np.array_equal(x, y) for y in pool):
                    pool.append(x)
                break
    return pool[:6]


def direction(x, op, step, rng, pool):
    d = np.zeros_like(x)
    if op == 0:  # one terrain-mask coordinate
        d[int(rng.integers(0, MASK_END))] = step
    elif op == 1:  # local mask patch
        mode = int(rng.integers(0, 4))
        r, c = rng.integers(0, 9, size=2)
        for rr in range(int(r), int(r)+3):
            for cc in range(int(c), int(c)+3):
                d[mode*121 + rr*11 + cc] = rng.normal(0, step)
    elif op == 2:  # selected pixels from one mask
        mode = int(rng.integers(0, 4))
        ids = mode*121 + rng.choice(121, 12, replace=False)
        d[ids] = rng.normal(0, step, len(ids))
    elif op == 3:  # single neural bias
        d[int(rng.integers(MASK_END, BIAS_END))] = step
    elif op == 4:
        n = int(rng.choice([2, 4, 8]))
        ids = rng.choice(np.arange(MASK_END, BIAS_END), n, replace=False)
        d[ids] = rng.normal(0, step, n)
    elif op == 5:
        n = int(rng.choice([8, 16, 32]))
        ids = rng.choice(np.arange(BIAS_END, WEIGHT_END), n, replace=False)
        d[ids] = rng.normal(0, step, n)
    elif op == 6:
        n = int(rng.choice([16, 32, 64]))
        start = int(rng.integers(BIAS_END, WEIGHT_END-n+1))
        d[start:start+n] = rng.normal(0, step, n)
    elif op == 7:
        d[int(rng.integers(0, MASK_END))] = float(rng.choice([-step, step]))
        d[int(rng.integers(MASK_END, BIAS_END))] = float(rng.choice([-step, step]))
    else:
        if len(pool) > 1:
            donor = pool[int(rng.integers(1, len(pool)))]
            block = int(rng.integers(0, 3))
            a, b = [(0, MASK_END), (MASK_END, BIAS_END),
                    (BIAS_END, WEIGHT_END)][block]
            ids = rng.choice(np.arange(a, b), min(32, b-a), replace=False)
            d[ids] = step * (donor[ids] - x[ids])
        else:
            d[int(rng.integers(0, MASK_END))] = step
    return d


def cases_for_round(rng, baseline):
    hardest = sorted(ALL, key=lambda k: baseline[k], reverse=True)
    quick = hardest[:5]
    for m in range(6):
        choices = [(m, s) for s in range(5) if (m, s) not in quick]
        if choices:
            quick.append(choices[int(rng.integers(len(choices)))])
    others = [k for k in ALL if k not in quick]
    rng.shuffle(others)
    quick.extend(others[:max(0, 12-len(quick))])
    balanced = list(quick)
    for k in hardest:
        if len(balanced) >= 17:
            break
        if k not in balanced:
            balanced.append(k)
    others = [k for k in ALL if k not in balanced]
    rng.shuffle(others)
    balanced.extend(others[:max(0, 22-len(balanced))])
    return quick, balanced


def choose_diverse(candidates, count, key, rng):
    """Best + different operators + exploratory wildcard, no duplicate trials."""
    ranked = sorted(candidates, key=key)
    if not ranked:
        return []
    chosen = ranked[:max(1, count//2)]
    ids = {c['trial'] for c in chosen}
    ops = {c['op'] for c in chosen}
    for c in ranked:
        if len(chosen) >= count - 1:
            break
        if c['trial'] not in ids and c['op'] not in ops:
            chosen.append(c)
            ids.add(c['trial'])
            ops.add(c['op'])
    for c in ranked:
        if len(chosen) >= count - 1:
            break
        if c['trial'] not in ids:
            chosen.append(c)
            ids.add(c['trial'])
    unpicked = [c for c in candidates if c['trial'] not in ids]
    if len(chosen) < count and unpicked:
        chosen.append(unpicked[int(rng.integers(len(unpicked)))])
    return chosen[:count]


def atomic_save(best, pool, state):
    RESULTS.mkdir(parents=True, exist_ok=True)
    temp = STATE.with_suffix('.tmp')
    with temp.open('wb') as file:
        np.savez_compressed(file, best=best, pool=np.stack(pool),
                            state=np.array(json.dumps(state)))
    os.replace(temp, STATE)
    temp = BEST.with_suffix('.tmp')
    with temp.open('wb') as file:
        np.save(file, best)
    os.replace(temp, BEST)


def append_log(rows):
    new_file = not HISTORY.exists() or HISTORY.stat().st_size == 0
    with HISTORY.open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def search(rounds, trials, finalists, seed, target, max_hours):
    RESULTS.mkdir(parents=True, exist_ok=True)
    udp = morphing_rover_UDP()
    lower, upper = [np.asarray(a, dtype=float) for a in udp.get_bounds()]
    rng = np.random.default_rng(seed)
    if STATE.is_file():
        with np.load(STATE, allow_pickle=False) as data:
            best = data['best'].astype(float)
            pool = [p.copy() for p in data['pool']]
            state = json.loads(data['state'].item())
        rng.bit_generator.state = state['rng_state']
        print(f"RESUME from completed round {state['rounds_done']}", flush=True)
    else:
        best, source = find_seed()
        pool = seed_elites(best, lower, upper)
        state = dict(rounds_done=0, trials_seen=0, full_evals=0,
                     wins=[0]*len(OPS), attempts=[0]*len(OPS),
                     steps=START_SCALES.copy(), stagnation=0, seed=seed)
        print(f"Starting from {source}", flush=True)
    if not valid(best, lower, upper) or any(not valid(p, lower, upper) for p in pool):
        raise ValueError('Invalid ESA chromosome/checkpoint')
    official_best = float(udp.fitness(best.tolist())[0])
    if not np.isfinite(official_best):
        raise ValueError('Nonfinite official fitness')
    profile, baseline = evaluate_cases(udp, best, ALL)
    if abs(profile-official_best) > 1e-4:
        raise ValueError('Official fitness differs from 30 scenario average')
    print(f'OFFICIAL START FITNESS: {official_best:.9f}', flush=True)
    t_start = time.monotonic()
    deadline = t_start + 3600 * max_hours if max_hours > 0 else float('inf')
    if official_best < target:
        print('Target already reached by checkpoint.', flush=True)
        return
    try:
        for _ in range(rounds):
            if time.monotonic() >= deadline:
                print('TIME BUDGET REACHED before next round.', flush=True)
                break
            round_id = state['rounds_done']+1
            quick_cases, balanced_cases = cases_for_round(rng, baseline)
            qbase = np.mean([baseline[k] for k in quick_cases])
            bbase = np.mean([baseline[k] for k in balanced_cases])
            print(f'\nROUND {round_id}: best={official_best:.9f} quick={qbase:.5f} balanced={bbase:.5f}', flush=True)
            p = 0.4 + (np.asarray(state['wins'])+1)/(np.asarray(state['attempts'])+2)
            p /= p.sum()
            records, candidates, seen = [], [], set()
            for pair in range((trials+1)//2):
                op = pair if pair < len(OPS) else int(rng.choice(len(OPS), p=p))
                scale = float(rng.choice([0.1, 0.35, 1.0, 2.5, 7.0]))
                step = state['steps'][op]*scale
                parent = best
                if len(pool) > 1 and state['stagnation'] >= 2 and rng.random() < 0.12:
                    parent = pool[int(rng.integers(1, len(pool)))]
                delta = direction(parent, op, step, rng, pool)
                for sign in (1, -1):
                    trial = len(records)+1
                    if trial > trials:
                        break
                    x = repair(parent + sign*delta, lower, upper)
                    rec = dict(round=round_id, trial=trial, operator=OPS[op], step=step,
                               quick='', balanced='', full='', improved=False, best_full=official_best)
                    records.append(rec)
                    key = x.tobytes()
                    if key in seen or np.array_equal(x, best) or not valid(x, lower, upper):
                        print(f'Trial {trial}/{trials} duplicate/no-op skipped', flush=True)
                        continue
                    seen.add(key)
                    q, cache = evaluate_cases(udp, x, quick_cases)
                    rec['quick'] = q
                    print(f'Quick {trial}/{trials} {OPS[op]}: {q:.6f} ({q-qbase:+.6f})', flush=True)
                    if np.isfinite(q):
                        candidates.append(dict(trial=trial, op=op, x=x, q=q, cache=cache))
            state['trials_seen'] += len(records)
            shortlist = choose_diverse(candidates, min(16, len(candidates)), lambda a: a['q'], rng)
            balanced = []
            for c in shortlist:
                b, cache = evaluate_cases(udp, c['x'], balanced_cases, c['cache'])
                records[c['trial']-1]['balanced'] = b
                if np.isfinite(b):
                    balanced.append({**c, 'b': b, 'cache': cache})
                print(f"Balanced {c['trial']}: {b:.6f} ({b-bbase:+.6f})", flush=True)
            selected = choose_diverse(balanced, min(finalists, len(balanced)), lambda a: a['b'], rng)
            won = False
            for c in selected:
                score = float(udp.fitness(c['x'].tolist())[0])
                state['full_evals'] += 1
                state['attempts'][c['op']] += 1
                better = bool(np.isfinite(score) and score < official_best-1e-8)
                rec = records[c['trial']-1]
                rec['full'] = score
                rec['improved'] = better
                if better:
                    official_best = score
                    best = c['x'].copy()
                    state['wins'][c['op']] += 1
                    state['steps'][c['op']] = min(1.0, state['steps'][c['op']]*1.08)
                    pool.insert(0, best.copy())
                    pool = pool[:6]
                    won = True
                    state['rng_state'] = rng.bit_generator.state
                    atomic_save(best, pool, state)  # save new record without waiting for end of round
                    print(f'*** NEW OFFICIAL RECORD: {score:.9f} ***', flush=True)
                print(f"Full {c['trial']} {OPS[c['op']]}: {score:.9f}", flush=True)
                if official_best < target:
                    break
            if won:
                profile, baseline = evaluate_cases(udp, best, ALL)
                if abs(profile-official_best) > 1e-4:
                    raise ValueError('New full fitness and per-scenario average disagree')
                state['stagnation'] = 0
            else:
                state['stagnation'] += 1
                if state['stagnation'] % 3 == 0:
                    state['steps'] = [min(0.5, v*1.6) for v in state['steps']]
            state['rounds_done'] = round_id
            state['rng_state'] = rng.bit_generator.state
            for rec in records:
                rec['best_full'] = official_best
            atomic_save(best, pool, state)
            append_log(records)
            print(f"ROUND {round_id} DONE | best={official_best:.9f} | total trials={state['trials_seen']} | full={state['full_evals']}", flush=True)
            if official_best < target:
                print('TARGET REACHED!', flush=True)
                break
            if time.monotonic() >= deadline:
                print('TIME BUDGET REACHED after finished round.', flush=True)
                break
    except KeyboardInterrupt:
        # Best score is saved immediately on every successful full evaluation.
        print('\nINTERRUPTED. Latest verified best saved; partial round may replay.', flush=True)
        raise SystemExit(130)
    print(f'\nFINAL OFFICIAL FITNESS: {official_best:.9f}', flush=True)
    print(f'CHECKPOINT: {BEST}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int, default=1, help='Number of additional rounds')
    parser.add_argument('--trials', type=int, default=36, help='Paired candidate evaluations per round')
    parser.add_argument('--finalists', type=int, default=8, help='Maximum official full evaluations per round')
    parser.add_argument('--seed', type=int, default=2043)
    parser.add_argument('--target', type=float, default=3.9)
    parser.add_argument('--max-hours', type=float, default=0, help='Stop after finished round if budget exceeded; 0 unlimited')
    args = parser.parse_args()
    if args.rounds < 1 or args.trials < 18 or args.finalists < 1 or args.finalists > args.trials or args.max_hours < 0:
        parser.error('rounds >=1, trials >=18, 1<=finalists<=trials, max-hours >=0')
    search(args.rounds, args.trials, args.finalists, args.seed, args.target, args.max_hours)
