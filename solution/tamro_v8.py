"""TAMRO v8: original full-fitness mask-focused trust-region / racing optimizer.

ESA's 30-scenario fitness is always the criterion for accepting a new record.
No public third-party chromosomes, precomputed outcomes, or evaluation modifications.
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from morphing_udp import Rover, morphing_rover_UDP

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'solution' / 'results'
BEST_PATH = RESULTS / 'tamro_v8_best.npy'
STATE_PATH = RESULTS / 'tamro_v8_state.npz'
HISTORY_PATH = RESULTS / 'tamro_v8_history.csv'
REPORT_PATH = RESULTS / 'tamro_v8_report.json'
CASES = [(m, s) for m in range(6) for s in range(5)]
MASK_END, BIAS_END, WEIGHT_END, DIM = 484, 630, 19126, 19133
CENTERS = [60, 181, 302, 423]
OPS = ('MASK_LINE', 'MASK_PAIR', 'MASK_PATCH', 'BIAS_SINGLE',
       'BIAS_GROUP', 'WEIGHT_SPARSE', 'ELITE_FUSION', 'ARCH_STEP')
FIELDS = ['round', 'trial', 'operator', 'coordinate', 'step', 'quick',
          'full30', 'official', 'accepted', 'best', 'elapsed_seconds']
START_RECORD = 3.884752989


def output(*v):
    print(*v, flush=True)


def valid(x, lo, hi):
    return (x.shape == (DIM,) and np.all(np.isfinite(x)) and
            np.all(x >= lo) and np.all(x <= hi) and
            np.array_equal(x[WEIGHT_END:], np.rint(x[WEIGHT_END:])) and
            all(x[i] >= 1e-16 for i in CENTERS))


def repair(x, lo, hi):
    y = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
    y[WEIGHT_END:] = np.rint(y[WEIGHT_END:])
    for i in CENTERS:
        y[i] = max(float(y[i]), 1e-16)
    return y


def atomic_bytes(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_best(best):
    atomic_bytes(BEST_PATH, lambda f: np.save(f, best, allow_pickle=False))


def save_state(best, elite, state, rng):
    state['rng_state'] = rng.bit_generator.state
    atomic_bytes(STATE_PATH, lambda f: np.savez_compressed(
        f, best=best, elite=np.stack(elite), state=json.dumps(state)))
    save_best(best)


def load_vector(locations, lo, hi):
    for loc in locations:
        if loc.is_file():
            x = np.load(loc, allow_pickle=False).astype(np.float64)
            if not valid(x, lo, hi):
                raise ValueError(f'Invalid checkpoint or ESA bounds: {loc}')
            return x, loc
    raise FileNotFoundError('Verified TAMRO v7 checkpoint not found. Preserve v7 and install v8 in the SAME repo.')


def starting_points(lo, hi):
    x, origin = load_vector([
        RESULTS / 'tamro_final_120_best.npy',
        ROOT / 'solution' / 'checkpoints' / 'tamro_final_120_best.npy',
        ROOT / 'solution' / 'checkpoints' / 'tamro_v7_best.npy',
    ], lo, hi)
    return x, origin


def initial_hot():
    hot = {'138': 3.0}
    loc = RESULTS / 'tamro_final_120_state.npz'
    if loc.is_file():
        try:
            with np.load(loc, allow_pickle=False) as data:
                info = json.loads(str(data['metadata'].item()))
                for k, v in info.get('active', {}).items():
                    if 0 <= int(k) < WEIGHT_END:
                        hot[str(k)] = max(float(v), hot.get(str(k), 0.0))
        except (OSError, KeyError, ValueError, TypeError) as e:
            output('Prior hotspot information unavailable:', e)
    return hot


def pick_coordinate(rng, hot, low, high):
    eligible = [(int(k), max(0.0, float(v))) for k, v in hot.items()
                if low <= int(k) < high]
    if eligible and rng.random() < .51:
        coords, weights = zip(*eligible)
        weights = np.sqrt(np.asarray(weights) + .5)
        return int(rng.choice(coords, p=weights / weights.sum()))
    return int(rng.integers(low, high))


def propose(rng, best, elite, state, op, small=False):
    x = best.copy()
    hot = state['hot']
    coord = -1
    # True trust-region adjustments, not 19,133-D dense random walk.
    if op == 0:  # focus on 1D mask, with ± and logarithmic step sizes
        coord = pick_coordinate(rng, hot, 0, MASK_END)
        if state['focus'] and rng.random() < .38:
            coord = int(state['focus'][0])
        step = float(np.exp(rng.uniform(np.log(1e-6), np.log(.012))))
        if state['focus'] and coord == int(state['focus'][0]) and rng.random() < .70:
            step = float(state['focus'][1]) * float(rng.choice([.25, .5, 1., 1.5, 2., 3.]))
        step *= float(rng.choice([-1., 1.]))
        x[coord] += step
    elif op == 1:  # several nearby terrain coordinates, sparse
        coord = pick_coordinate(rng, hot, 0, MASK_END)
        mode, within = divmod(coord, 121)
        r, c = divmod(within, 11)
        options = [mode * 121 + rr * 11 + cc for rr in range(max(0, r-1), min(11, r+2))
                   for cc in range(max(0, c-1), min(11, c+2))]
        n = min(len(options), int(rng.choice([2, 3, 4])))
        ids = rng.choice(options, n, replace=False)
        step = float(np.exp(rng.uniform(np.log(2e-6), np.log(.006))))
        x[ids] += rng.normal(0., step, n)
    elif op == 2:  # small patch in ONE morphology mask
        mode = int(rng.integers(4))
        r, c = rng.integers(0, 9, size=2)
        ids = [mode*121 + rr*11+cc for rr in range(int(r), int(r)+3)
               for cc in range(int(c), int(c)+3)]
        coord = ids[4]
        step = float(np.exp(rng.uniform(np.log(2e-6), np.log(.004))))
        x[ids] += rng.normal(0., step, len(ids))
    elif op == 3:
        coord = pick_coordinate(rng, hot, MASK_END, BIAS_END)
        step = float(np.exp(rng.uniform(np.log(1e-5), np.log(.018))))
        x[coord] += step * float(rng.choice([-1, 1]))
    elif op == 4:
        n = int(rng.choice([2, 3, 6]))
        ids = rng.choice(np.arange(MASK_END, BIAS_END), n, replace=False)
        coord = int(ids[0])
        step = float(np.exp(rng.uniform(np.log(1e-4), np.log(.025))))
        x[ids] += rng.normal(0., step, n)
    elif op == 5:
        n = int(rng.choice([2, 8, 24]))
        ids = rng.choice(np.arange(BIAS_END, WEIGHT_END), n, replace=False)
        coord = int(ids[0])
        step = float(np.exp(rng.uniform(np.log(1e-4), np.log(.04))))
        x[ids] += rng.normal(0., step, n)
    elif op == 6:
        donor = elite[int(rng.integers(1, len(elite)))] if len(elite)>1 else best
        start, end = [(0, MASK_END), (MASK_END, BIAS_END),
                      (BIAS_END, WEIGHT_END)][int(rng.choice(3, p=[.65,.30,.05]))]
        ids = rng.choice(np.arange(start, end), int(rng.choice([2, 4, 8])), replace=False)
        coord = int(ids[0])
        step = float(rng.choice([.1, .3, .7, 1.0]))
        x[ids] += step*(donor[ids]-best[ids])
        if np.array_equal(x, best):
            coord = pick_coordinate(rng, hot, 0, MASK_END)
            x[coord] += float(rng.choice([-1,1]))*.0003
    else:
        coord = int(rng.integers(WEIGHT_END, DIM))
        step = float(rng.choice([-1,1]))
        x[coord] += step
    if small and coord < WEIGHT_END:
        x = best + .35*(x-best)
    return x, coord, float(step)


def evaluate(udp, x, cases, cache, stopped):
    missing = [case for case in cases if case not in cache]
    if missing:
        rover = Rover(x.tolist())
        for m, s in missing:
            if stopped():
                return None
            p, q = udp.run_single_scenario(rover, m, s)
            val = (1 + float(p)) * float(q)
            if not np.isfinite(val):
                return None
            cache[(m, s)] = val
    return float(np.mean([cache[c] for c in cases]))


def panel_for_round(rng, baseline):
    # Hard episodes plus stratification: low risk of selecting on one map only.
    ranked = sorted(CASES, key=lambda c: baseline[c], reverse=True)
    chosen = ranked[:7]
    for m in range(6):
        possibilities = [(m, s) for s in range(5) if (m, s) not in chosen]
        if possibilities:
            chosen.append(possibilities[int(rng.integers(len(possibilities)))])
    extras = [c for c in CASES if c not in chosen]
    rng.shuffle(extras)
    chosen.extend(extras[:max(0, 16 - len(chosen))])
    return chosen[:16]


def probability(state):
    attempts = np.asarray(state['attempts'], dtype=float)
    wins = np.asarray(state['wins'], dtype=float)
    # Exploration with a strong evidence-based emphasis on 1D mask successes.
    prior = np.asarray([.41, .14, .10, .12, .08, .07, .07, .01])
    scores = prior * (.65 + 2.0*(wins + 1.0) / (attempts + 3.0))
    scores[0] = max(scores[0], .18)
    return scores / scores.sum()


def add_hot(state, prev, new):
    delta = np.abs(new[:WEIGHT_END]-prev[:WEIGHT_END])
    changed = np.flatnonzero(delta > 1e-12)
    if len(changed) > 48:
        changed = changed[np.argsort(delta[changed])[-48:]]
    for idx in changed:
        key = str(int(idx))
        state['hot'][key] = float(state['hot'].get(key, 0.0) + 3.0)
    if len(state['hot']) > 180:
        keys = sorted(state['hot'], key=state['hot'].get, reverse=True)[:180]
        state['hot'] = {k: state['hot'][k] for k in keys}
    if len(changed) == 1 and int(changed[0]) < MASK_END:
        i = int(changed[0]); state['focus'] = [i, float(abs(new[i] - prev[i]))]


def log_rows(rows):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not HISTORY_PATH.is_file() or HISTORY_PATH.stat().st_size == 0
    with HISTORY_PATH.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def report(state, score, source, elapsed):
    info = dict(algorithm='TAMRO v8 (mask-focused coordinate trust-region and racing)',
                official_fitness=float(score), previous_record=START_RECORD,
                rounds=state['rounds'], evaluations=state['evaluations'],
                full30=state['full30'], official_checks=state['official_checks'],
                wall_seconds=round(float(elapsed), 2), seed=str(source),
                checkpoint=str(BEST_PATH), uses_third_party_vectors=False)
    temp = REPORT_PATH.with_suffix('.tmp')
    temp.write_text(json.dumps(info, indent=2), encoding='utf-8')
    os.replace(temp, REPORT_PATH)


def run(seconds, seed, batch, finalists, target):
    if not (4 <= batch <= 100 and 1 <= finalists <= batch):
        raise ValueError('batch must be 4..100, finalists must be 1..batch')
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    deadline = t0 + max(0.0, seconds-35.0)
    near_end = lambda: time.monotonic() >= deadline
    udp = morphing_rover_UDP()
    lo, hi = (np.asarray(v, dtype=np.float64) for v in udp.get_bounds())
    rng = np.random.default_rng(seed)
    v7, v7_file = starting_points(lo, hi)
    # Keep v7 as a guaranteed fallback and independently check every resume.
    v7_score = float(udp.fitness(v7.tolist())[0])
    if abs(v7_score - START_RECORD) > 2e-4:
        raise RuntimeError(f'Expected verified v7 ~{START_RECORD:.9f}, got {v7_score:.9f}. Verify checkpoint before running.')
    if STATE_PATH.is_file():
        with np.load(STATE_PATH, allow_pickle=False) as d:
            best = d['best'].astype(float)
            elite = [a.copy() for a in d['elite']]
            state = json.loads(str(d['state'].item()))
        rng.bit_generator.state = state['rng_state']
        source = STATE_PATH
        output(f'RESUMING v8 from round {state["rounds"]}')
    else:
        best = v7.copy()
        elite = [best.copy()]
        for candidate in [RESULTS/'tamro_v6_best.npy', ROOT/'solution'/'checkpoints'/'tamro_v6_best.npy',
                          RESULTS/'tamro_v5_6_best.npy']:
            if candidate.is_file():
                prior = np.load(candidate, allow_pickle=False)
                if valid(prior, lo, hi) and not any(np.array_equal(prior, y) for y in elite):
                    elite.append(prior.copy())
        state = dict(rounds=0, evaluations=0, full30=0, official_checks=0,
                     attempts=[0]*len(OPS), wins=[0]*len(OPS),
                     hot=initial_hot(), focus=None, stagnation=0, seed=seed)
        source = v7_file
    if not valid(best, lo, hi) or any(not valid(x, lo, hi) for x in elite):
        raise RuntimeError('Invalid ESA chromosome or resume state')
    score = float(udp.fitness(best.tolist())[0]); state['official_checks'] += 1
    if v7_score + 1e-7 < score:
        output('Recovered better v7 checkpoint; resetting incumbent to v7.')
        best = v7.copy(); score = v7_score
        elite.insert(0, best.copy())
    output(f'ESA OFFICIAL START: {score:.9f} | from {source} | hard budget {seconds/60:.1f} minutes')
    base = {}
    measured = evaluate(udp, best, CASES, base, near_end)
    if measured is None or abs(measured - score) > 1e-4:
        raise RuntimeError('Official ESA full fitness mismatch on initial candidate')
    save_state(best, elite[:8], state, rng)
    if score < target:
        report(state, score, source, time.monotonic()-t0)
        return
    try:
        while not near_end():
            rid = state['rounds']+1
            panel = panel_for_round(rng, base)
            panel_base = float(np.mean([base[c] for c in panel]))
            p = probability(state)
            output(f'\nROUND {rid} | best={score:.9f} | remaining={(deadline-time.monotonic())/60:.1f} min')
            output('Search mix: direct official-compatible 30-case for mask singles; scenario racing for other operators.')
            rows, cand = [], []
            for it in range(1, batch+1):
                if near_end():
                    break
                # Periodically force exploration; otherwise bandit adaptation.
                op = (rid + it) % len(OPS) if it <= 8 else int(rng.choice(len(OPS), p=p))
                if it % 3 == 0:
                    op = 0
                x0, idx, step = propose(rng, best, elite, state, op,
                                        small=(state['stagnation'] >= 5 and rng.random() < .5))
                x = repair(x0, lo, hi)
                row = dict(round=rid, trial=it, operator=OPS[op], coordinate=idx,
                           step=step, quick='', full30='', official='', accepted=0,
                           best=score, elapsed_seconds=round(time.monotonic()-t0,1))
                rows.append(row)
                if np.array_equal(x, best) or not valid(x, lo, hi):
                    continue
                cache = {}
                state['attempts'][op] += 1
                # Single mask changes may influence only one scenario. Do not
                # reject them using misleading short lists (learned from v7).
                direct = (op == 0 or (op == 3 and rng.random() < .25))
                cases = CASES if direct else panel
                measured_val = evaluate(udp, x, cases, cache, near_end)
                if measured_val is None:
                    break
                state['evaluations'] += 1
                if direct:
                    row['full30'] = measured_val
                    state['full30'] += 1
                    output(f'  Full30 {it}/{batch} {OPS[op]} idx={idx}: {measured_val:.9f}')
                    if measured_val < score-1e-7:
                        official = float(udp.fitness(x.tolist())[0])
                        state['official_checks'] += 1
                        row['official'] = official
                        if not np.isfinite(official) or abs(official-measured_val) > 1e-4:
                            raise RuntimeError('ESA official/30-case disagreement')
                        if official < score-1e-7:
                            previous = best.copy()
                            best = x.copy(); score = official
                            state['wins'][op] += 1; state['stagnation'] = 0
                            add_hot(state, previous, best)
                            elite.insert(0, best.copy()); elite = elite[:8]
                            # persist the previous round's state immediately
                            save_state(best, elite, state, rng)
                            row['accepted'] = 1
                            output(f'*** NEW ESA-VERIFIED PERSONAL RECORD: {score:.9f} ***')
                            base = dict(cache)
                    if score < target:
                        break
                else:
                    row['quick'] = measured_val
                    cand.append(dict(x=x, op=op, row=row, quick=measured_val,
                                     cache=cache, idx=idx))
            # More reliable shortlisted 30-case scores; plus wildcards to reduce
            # sample-panel bias. This is NOT fitness substitution.
            ranked = sorted(cand, key=lambda c: c['quick']-panel_base)
            chosen = ranked[:min(len(ranked), max(1, finalists-2))]
            selected_ids = {id(c) for c in chosen}
            others = [c for c in ranked if id(c) not in selected_ids]
            for op in range(len(OPS)):
                if len(chosen) >= finalists-1:
                    break
                match = next((c for c in others if c['op'] == op), None)
                if match is not None:
                    chosen.append(match); others = [t for t in others if id(t) != id(match)]
            if len(chosen) < finalists and others:
                chosen.append(others[int(rng.integers(len(others)))])
            for c in chosen[:finalists]:
                if near_end():
                    break
                full = evaluate(udp, c['x'], CASES, c['cache'], near_end)
                if full is None:
                    break
                c['row']['full30'] = full
                state['full30'] += 1
                output(f'  Full30 {c["row"]["trial"]}/{batch} {OPS[c["op"]]}: {full:.9f}')
                if full < score-1e-7:
                    official = float(udp.fitness(c['x'].tolist())[0])
                    state['official_checks'] += 1
                    c['row']['official'] = official
                    if not np.isfinite(official) or abs(official-full) > 1e-4:
                        raise RuntimeError('ESA official/30-case disagreement')
                    if official < score-1e-7:
                        previous = best.copy(); best = c['x'].copy(); score = official
                        state['wins'][c['op']] += 1; state['stagnation'] = 0
                        add_hot(state, previous, best)
                        elite.insert(0, best.copy()); elite = elite[:8]
                        save_state(best, elite, state, rng)
                        c['row']['accepted'] = 1
                        output(f'*** NEW ESA-VERIFIED PERSONAL RECORD: {score:.9f} ***')
                        base = dict(c['cache'])
                if score < target:
                    break
            # Pool against losses from all other mutations.
            if not any(row['accepted'] for row in rows):
                state['stagnation'] += 1
                if state['stagnation'] >= 8 and state['focus'] is not None:
                    # Avoid endlessly exploiting the same coordinate without progress.
                    state['focus'] = None
                    state['stagnation'] = 0
            for row in rows:
                row['best'] = score
            state['rounds'] = rid
            log_rows(rows)
            save_state(best, elite, state, rng)
            report(state, score, source, time.monotonic()-t0)
            output(f'ROUND {rid} DONE | BEST={score:.9f} | evaluated={state["evaluations"]} | full30={state["full30"]}')
            if score < target:
                output('TARGET REACHED')
                break
    except KeyboardInterrupt:
        output('Ctrl+C received: saved last ESA-verified record.')
    finally:
        save_state(best, elite, state, rng)
        report(state, score, source, time.monotonic()-t0)
        output(f'FINAL ESA-VERIFIED FITNESS: {score:.9f}')
        output(f'CHECKPOINT: {BEST_PATH}')
        output(f'Elapsed minutes: {(time.monotonic()-t0)/60:.2f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seconds', type=float, required=True)
    p.add_argument('--seed', type=int, default=2048)
    p.add_argument('--batch', type=int, default=22)
    p.add_argument('--finalists', type=int, default=5)
    p.add_argument('--target', type=float, default=1.85)
    a = p.parse_args()
    run(a.seconds, a.seed, a.batch, a.finalists, a.target)


if __name__ == '__main__':
    main()
