"""TAMRO Final 120: original, budget-limited adaptive hybrid search.

Uses only user's own TAMRO checkpoints and ESA's official simulator.
The actual 30-scenario ESA fitness validates every accepted record.
This is not a trained model or a copied third-party solution.
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from morphing_udp import Rover, morphing_rover_UDP

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'solution' / 'results'
BEST = OUT / 'tamro_final_120_best.npy'
STATE = OUT / 'tamro_final_120_state.npz'
HISTORY = OUT / 'tamro_final_120_history.csv'
REPORT = OUT / 'tamro_final_120_report.json'
ALL_CASES = [(m, s) for m in range(6) for s in range(5)]
MASK_END, BIAS_END, WEIGHT_END = 484, 630, 19126
CENTERS = (60, 181, 302, 423)
OPS = (
    'MASK_SINGLE', 'MASK_PATCH', 'BIAS_SINGLE', 'BIAS_GROUP',
    'WEIGHT_SPARSE', 'WEIGHT_BLOCK', 'ELITE_DIFFERENCE', 'FUSION',
    'LOCAL_SUBSPACE', 'ARCH_STEP',
)
BASE_SIGMA = np.array([0.0008, .006, .008, .025, .015, .025, .25, .012, .009, 1.0])
LOG_COLUMNS = [
    'round', 'trial', 'operator', 'sigma', 'quick', 'balanced',
    'full30', 'official', 'accepted', 'incumbent', 'seconds',
]


def say(*args):
    print(*args, flush=True)


def valid(x, lo, hi):
    return (x.shape == lo.shape and x.size == 19133
            and np.isfinite(x).all()
            and np.all(x >= lo) and np.all(x <= hi)
            and np.array_equal(x[WEIGHT_END:], np.rint(x[WEIGHT_END:])))


def fix(x, lo, hi):
    y = np.clip(x, lo, hi)
    y[WEIGHT_END:] = np.rint(y[WEIGHT_END:])
    for i in CENTERS:
        y[i] = max(float(y[i]), max(float(lo[i]), 1e-16))
    return y


def read_initial(lo, hi):
    locations = [
        OUT / 'tamro_v6_best.npy',
        ROOT / 'solution' / 'checkpoints' / 'tamro_v6_best.npy',
    ]
    for path in locations:
        if path.exists():
            x = np.load(path, allow_pickle=False).astype(float)
            if valid(x, lo, hi):
                return x, path
            raise ValueError(f'Invalid chromosome: {path}')
    raise FileNotFoundError('TAMRO v6 checkpoint missing. Do NOT start from example rover.')


def read_pool(best, lo, hi):
    pool = [best.copy()]
    poolpath = OUT / 'tamro_v6_state.npz'
    if poolpath.exists():
        with np.load(poolpath, allow_pickle=False) as data:
            if 'pool' in data:
                for x in data['pool']:
                    if valid(x, lo, hi) and not any(np.array_equal(x, p) for p in pool):
                        pool.append(x.copy())
    for tag in ('v5_6', 'v5_5', 'v5', 'v4_4'):
        for folder in (OUT, ROOT / 'solution' / 'checkpoints'):
            path = folder / f'tamro_{tag}_best.npy'
            if path.exists():
                x = np.load(path, allow_pickle=False).astype(float)
                if valid(x, lo, hi) and not any(np.array_equal(x, p) for p in pool):
                    pool.append(x)
                break
    return pool[:10]


def save_atomic(x, pool, state):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, best=x, pool=np.stack(pool), metadata=json.dumps(state))
    os.replace(tmp, STATE)
    tmp = BEST.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.save(f, x)
    os.replace(tmp, BEST)


def append_history(rows):
    first = not HISTORY.exists() or HISTORY.stat().st_size == 0
    with HISTORY.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if first:
            writer.writeheader()
        writer.writerows(rows)


def profile_cases(udp, x, cases, cache, should_stop):
    """Progressively evaluate requested cases, reusing prior partial evaluations."""
    missing = [key for key in cases if key not in cache]
    if missing:
        rover = Rover(x.tolist())
        for key in missing:
            if should_stop():
                return None
            p, q = udp.run_single_scenario(rover, *key)
            value = (1 + float(p)) * float(q)
            if not np.isfinite(value):
                return None
            cache[key] = value
    return float(np.mean([cache[key] for key in cases]))


def choose_cases(rng, base, round_id):
    top = sorted(ALL_CASES, key=lambda k: base[k], reverse=True)
    # Challenge severe episodes, but still represent all six maps.
    quick = top[:4]
    for m in range(6):
        same = [(m, s) for s in range(5) if (m, s) not in quick]
        if same:
            quick.append(same[int(rng.integers(len(same)))])
    leftover = [p for p in ALL_CASES if p not in quick]
    rng.shuffle(leftover)
    quick.extend(leftover[:max(0, 12 - len(quick))])
    if len(quick) > 12:
        quick = quick[:12]
    balanced = list(quick)
    for case in top[:10]:
        if case not in balanced:
            balanced.append(case)
    leftover = [p for p in ALL_CASES if p not in balanced]
    rng.shuffle(leftover)
    balanced.extend(leftover[:max(0, 22 - len(balanced))])
    return quick, balanced[:22]


def sample_index(rng, state, a, b, chance=0.4):
    # Focus known useful coordinates but keep exploration unconstrained.
    hot = [int(v) for v in state['active'] if a <= int(v) < b]
    if hot and rng.random() < chance:
        return int(rng.choice(hot))
    if a == 0 and b == MASK_END and rng.random() < .10:
        return 138
    return int(rng.integers(a, b))


def make_delta(op, x, pool, state, sigma, rng):
    d = np.zeros_like(x)
    if op == 0:
        d[sample_index(rng, state, 0, MASK_END)] = sigma
    elif op == 1:
        mode = int(rng.integers(4))
        r, c = rng.integers(0, 9, size=2)
        for rr in range(int(r), int(r) + 3):
            for cc in range(int(c), int(c) + 3):
                d[mode * 121 + rr * 11 + cc] = rng.normal(0, sigma)
    elif op == 2:
        d[sample_index(rng, state, MASK_END, BIAS_END)] = sigma
    elif op == 3:
        k = int(rng.choice([2, 4, 8]))
        ids = rng.choice(np.arange(MASK_END, BIAS_END), k, replace=False)
        d[ids] = rng.normal(0, sigma, k)
    elif op == 4:
        k = int(rng.choice([8, 24, 64]))
        ids = rng.choice(np.arange(BIAS_END, WEIGHT_END), k, replace=False)
        d[ids] = rng.normal(0, sigma, k)
    elif op == 5:
        k = int(rng.choice([16, 48, 96]))
        start = int(rng.integers(BIAS_END, WEIGHT_END - k + 1))
        d[start:start + k] = rng.normal(0, sigma, k)
    elif op == 6:
        donor = pool[int(rng.integers(1, len(pool)))] if len(pool) > 1 else x
        if rng.random() < .5:
            a, b = 0, BIAS_END
        else:
            a, b = BIAS_END, WEIGHT_END
        ids = rng.choice(np.arange(a, b), int(rng.choice([4, 16, 40])), replace=False)
        d[ids] = sigma * (donor[ids] - x[ids])
        if not np.any(d):
            d[sample_index(rng, state, 0, MASK_END)] = sigma * 0.01
    elif op == 7:
        d[sample_index(rng, state, 0, MASK_END)] = sigma * float(rng.choice([-.5, .5, 1.]))
        d[sample_index(rng, state, MASK_END, BIAS_END)] = sigma * float(rng.choice([-1., 1.]))
        if rng.random() < .4:
            d[sample_index(rng, state, BIAS_END, WEIGHT_END)] = sigma * 0.5
    elif op == 8:
        area = int(rng.choice(3, p=[.48, .4, .12]))
        a, b = ((0, MASK_END), (MASK_END, BIAS_END), (BIAS_END, WEIGHT_END))[area]
        k = int(rng.choice([2, 4, 8]))
        indices = [sample_index(rng, state, a, b) for _ in range(k)]
        for i in indices:
            d[i] += rng.normal(0, sigma)
    else:
        index = int(rng.integers(WEIGHT_END, 19133))
        d[index] = float(rng.choice([-1, 1]))
    return d


def choose_diverse(rows, n, key, rng):
    """Mix measured performance, operator variety, and uncertain wildcards."""
    if not rows or n <= 0:
        return []
    ranked = sorted(rows, key=key)
    selected = ranked[:min(max(2, n//2), n)]
    used_ids = {r['trial'] for r in selected}
    used_ops = {r['op'] for r in selected}
    for r in ranked:
        if len(selected) >= n-1:
            break
        if r['trial'] not in used_ids and r['op'] not in used_ops:
            selected.append(r)
            used_ids.add(r['trial'])
            used_ops.add(r['op'])
    for r in ranked:
        if len(selected) >= n-1:
            break
        if r['trial'] not in used_ids:
            selected.append(r)
            used_ids.add(r['trial'])
    remaining = [r for r in rows if r['trial'] not in used_ids]
    if len(selected) < n and remaining:
        selected.append(remaining[int(rng.integers(len(remaining)))])
    return selected[:n]


def build_state(seed):
    return dict(rounds=0, attempts=[0]*len(OPS), wins=[0]*len(OPS),
                scales=BASE_SIGMA.tolist(), active={'138': 2.0},
                stagnation=0, evaluated=0, full_count=0, seed=seed)


def update_active(state, parent, winner):
    diff = np.abs(winner[:WEIGHT_END] - parent[:WEIGHT_END])
    changed = np.flatnonzero(diff > 1e-12)
    # Do not fill active store with 1000s of weights; prioritize impactful changes.
    if len(changed) > 32:
        changed = changed[np.argsort(diff[changed])[-32:]]
    for index in changed:
        key = str(int(index))
        state['active'][key] = float(state['active'].get(key, 0) + 1)
    if len(state['active']) > 150:
        top = sorted(state['active'], key=lambda k: state['active'][k], reverse=True)[:150]
        state['active'] = {key: state['active'][key] for key in top}


def export_report(state, score, source, elapsed):
    report = dict(
        algorithm='TAMRO FINAL 120', verified_full_fitness=score,
        total_rounds=state['rounds'], trials_evaluated=state['evaluated'],
        full30_measured=state['full_count'], elapsed_seconds=round(elapsed, 2),
        seed_source=str(source), checkpoint=str(BEST),
        note='Independent original algorithm; compare with public leaderboard only, no imported third-party vectors.'
    )
    tmp = REPORT.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2), encoding='utf-8')
    os.replace(tmp, REPORT)


def run(seconds, seed, batch, finalists, target):
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    # Keep 35s reserve for shutdown/checkpoint after a long last simulator call.
    deadline = start + max(0.0, seconds - 35.0)
    def near_deadline():
        return time.monotonic() >= deadline
    udp = morphing_rover_UDP()
    lo, hi = (np.asarray(a, dtype=float) for a in udp.get_bounds())
    rng = np.random.default_rng(seed)
    if STATE.exists():
        with np.load(STATE, allow_pickle=False) as f:
            best = f['best'].astype(float)
            pool = [np.asarray(v, dtype=float) for v in f['pool']]
            state = json.loads(str(f['metadata'].item()))
        rng.bit_generator.state = state['rng_state']
        source = STATE
        say(f'RESUME after round {state["rounds"]}')
    else:
        best, source = read_initial(lo, hi)
        pool = read_pool(best, lo, hi)
        state = build_state(seed)
    if not valid(best, lo, hi) or any(not valid(p, lo, hi) for p in pool):
        raise RuntimeError('Invalid ESA checkpoint or pool')
    # ESA official score remains the only ground truth for best.
    score = float(udp.fitness(best.tolist())[0])
    if not np.isfinite(score):
        raise RuntimeError('Nonfinite official score')
    say(f'OFFICIAL START FITNESS: {score:.9f}, elites={len(pool)}, budget={seconds/60:.1f} min')
    base_cache = {}
    profile = profile_cases(udp, best, ALL_CASES, base_cache, near_deadline)
    if profile is None or abs(profile - score) > 1e-4:
        raise RuntimeError('ESA official fitness does not match 30-scenario mean')
    save_atomic(best, pool, state)
    if score < target:
        say('Target already met by starting checkpoint')
        export_report(state, score, source, time.monotonic()-start)
        return
    try:
        while not near_deadline():
            rid = state['rounds'] + 1
            quick, balanced = choose_cases(rng, base_cache, rid)
            quick_base = np.mean([base_cache[k] for k in quick])
            balanced_base = np.mean([base_cache[k] for k in balanced])
            # Not a 19133-D CMA-ES: Bayesian-like operator reward plus small-group local ES.
            wins = np.array(state['wins'], dtype=float)
            attempts = np.array(state['attempts'], dtype=float)
            p = 0.30 + (wins + 1) / (attempts + 2)
            p /= p.sum()
            say(f'\nROUND {rid} | verified={score:.9f} | quick baseline={quick_base:.5f} | balanced baseline={balanced_base:.5f} | remaining={(deadline-time.monotonic())/60:.1f}min')
            candidates, records, seen = [], [], set()
            for pair in range((batch + 1)//2):
                if near_deadline():
                    break
                op = pair % len(OPS) if pair < len(OPS) else int(rng.choice(len(OPS), p=p))
                scale = float(rng.choice([.1, .3, 1., 2., 5., 10.]))
                sigma = float(state['scales'][op]) * scale
                parent = best
                if state['stagnation'] >= 2 and len(pool)>1 and rng.random() < .10:
                    parent = pool[int(rng.integers(1, len(pool)))]
                delta = make_delta(op, parent, pool, state, sigma, rng)
                for sign in (1, -1):
                    if near_deadline() or len(records) >= batch:
                        break
                    candidate = fix(parent + sign * delta, lo, hi)
                    trial = len(records)+1
                    row = dict(round=rid, trial=trial, operator=OPS[op], sigma=sigma,
                               quick='', balanced='', full30='', official='',
                               accepted=False, incumbent=score, seconds=round(time.monotonic()-start,1))
                    records.append(row)
                    unique = candidate.tobytes()
                    if unique in seen or np.array_equal(candidate, best) or not valid(candidate, lo, hi):
                        continue
                    seen.add(unique)
                    cache = {}
                    q = profile_cases(udp, candidate, quick, cache, near_deadline)
                    if q is None:
                        break
                    row['quick'] = q
                    candidates.append(dict(x=candidate, cache=cache, op=op, q=q, trial=trial, parent=parent))
                    state['evaluated'] += 1
                    say(f'Quick {trial}/{batch} {OPS[op]}: {q:.5f} delta={q-quick_base:+.5f}')
            shortlist = choose_diverse(candidates, min(14, len(candidates)), lambda c:c['q'], rng)
            balanced_rows = []
            for c in shortlist:
                if near_deadline():
                    break
                b = profile_cases(udp, c['x'], balanced, c['cache'], near_deadline)
                if b is None:
                    break
                c['b'] = b
                records[c['trial']-1]['balanced'] = b
                balanced_rows.append(c)
                say(f'Balanced {c["trial"]} {OPS[c["op"]]}: {b:.5f} delta={b-balanced_base:+.5f}')
            selected = choose_diverse(balanced_rows, min(finalists, len(balanced_rows)), lambda c:c['b'], rng)
            improved = False
            for c in selected:
                if near_deadline():
                    break
                # Cheap incremental 30-case evaluation reuses 22-case cache.
                f30 = profile_cases(udp, c['x'], ALL_CASES, c['cache'], near_deadline)
                if f30 is None:
                    break
                records[c['trial']-1]['full30'] = f30
                state['full_count'] += 1
                state['attempts'][c['op']] += 1
                say(f'Full30 {c["trial"]} {OPS[c["op"]]}: {f30:.9f}')
                if f30 < score - 1e-7 and not near_deadline():
                    # Verify with the official ESA function; never accept a partial score.
                    official = float(udp.fitness(c['x'].tolist())[0])
                    records[c['trial']-1]['official'] = official
                    if not np.isfinite(official) or abs(official-f30) > 1e-4:
                        raise RuntimeError('Official/independent 30-scenario evaluation mismatch')
                    if official < score-1e-7:
                        parent = best.copy()
                        best, score = c['x'].copy(), official
                        improved = True
                        state['wins'][c['op']] += 1
                        state['scales'][c['op']] = min(.5 if c['op']!=9 else 1., state['scales'][c['op']]*1.07)
                        state['stagnation'] = 0
                        update_active(state, parent, best)
                        pool.insert(0, best.copy())
                        pool = pool[:10]
                        state['rng_state'] = rng.bit_generator.state
                        save_atomic(best, pool, state)  # safe even if process stopped mid-round
                        records[c['trial']-1]['accepted'] = True
                        say(f'*** NEW OFFICIAL ESA RECORD: {score:.9f} ***')
                        # Refresh profile before choosing next round.
                        new_cache = c['cache']
                        base_cache = {k:new_cache[k] for k in ALL_CASES}
                if score < target:
                    break
            if not improved:
                state['stagnation'] += 1
                # Alternate searching smaller and larger perturbations when stuck.
                if state['stagnation'] % 3 == 0:
                    state['scales'] = [min(.25 if k!=9 else 1., v*1.35) for k,v in enumerate(state['scales'])]
                elif state['stagnation'] % 3 == 2:
                    state['scales'] = [max(1e-7 if k!=9 else 1., v*.83) for k,v in enumerate(state['scales'])]
            for rec in records:
                rec['incumbent'] = score
            state['rounds'] = rid
            state['rng_state'] = rng.bit_generator.state
            save_atomic(best, pool, state)
            append_history(records)
            export_report(state, score, source, time.monotonic()-start)
            say(f'ROUND {rid} DONE | best={score:.9f} | evaluated={state["evaluated"]} | full30={state["full_count"]}')
            if score < target:
                say('TARGET REACHED')
                break
    except KeyboardInterrupt:
        say('INTERRUPTED — verified best already safely checkpointed')
    finally:
        state['rng_state'] = rng.bit_generator.state
        save_atomic(best, pool, state)
        export_report(state, score, source, time.monotonic()-start)
        say(f'FINAL VERIFIED FITNESS: {score:.9f}')
        say(f'CHECKPOINT: {BEST}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=6900)
    parser.add_argument('--seed', type=int, default=2044)
    parser.add_argument('--batch', type=int, default=30)
    parser.add_argument('--finalists', type=int, default=6)
    parser.add_argument('--target', type=float, default=1.85)
    args = parser.parse_args()
    if args.seconds < 60 or args.batch < 20 or args.finalists < 1 or args.finalists > args.batch:
        parser.error('seconds>=60, batch>=20, 1<=finalists<=batch')
    run(args.seconds, args.seed, args.batch, args.finalists, args.target)
