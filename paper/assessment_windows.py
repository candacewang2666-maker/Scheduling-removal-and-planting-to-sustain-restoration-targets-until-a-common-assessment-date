"""Paired assessment of model trajectories using the project's spatial solver.

Run this file from the manuscript directory in the scheduling project.
The parent directory contains joint_control.py and independent_verification.py.
"""
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from joint_control import ACTIVE, BASE_ECOLOGY, SLOT, SLOTS, solver, treat

T = SLOT * SLOTS
H = 10
PULSE_START, PULSE_END = 42, 44
OUT = ROOT / "data"


def eligible_early():
    """All schedules whose first H time units end before the pulse."""
    periods = int((PULSE_START - H) // SLOT)
    codes = ["".join("1" if i in active else "0" for i in range(SLOTS))
             for active in combinations(range(periods), ACTIVE)]
    return set(product(codes, repeat=2))


def simulate(loss, amplitude, n=16, dt=.125, candidates=None, horizon=H):
    ecology = replace(BASE_ECOLOGY, invader_loss=loss)
    initial, advance = solver(n, dt, ecology)
    stops = {}
    step = 0

    def incoming(t):
        return amplitude if PULSE_START <= t < PULSE_END else 0.

    def project_step(states, removal, planting, unused):
        nonlocal step
        updated = advance(states, removal, planting, incoming(step*dt))
        step += 1
        return updated

    def record(slot, prefixes, states):
        done = [(i, (m.ljust(SLOTS, "0"), b.ljust(SLOTS, "0")))
                for i, (m, b) in enumerate(prefixes)
                if m.count("1") == b.count("1") == ACTIVE and "1" in (m[-1], b[-1])]
        if done:
            indices, keys = zip(*done)
            stops[slot] = keys, states[list(indices)]

    pairs, costs, final, _ = treat(initial, project_step, dt, candidates, ecology,
                                   observe_slot=record)
    assert step*dt == T
    index = {key: i for i, key in enumerate(pairs)}
    assert len(index) == (4900 if candidates is None else len(candidates))
    rows = []
    for slot, (keys, states) in stops.items():
        w = slot*SLOT
        times = np.arange(w, T+horizon+dt/2, dt)
        for start in range(0, len(keys), 64):
            group = keys[start:start+64]
            ids = [index[key] for key in group]
            state = states[start:start+len(group)]
            means = np.empty((len(group), len(times), 2))
            for i, t in enumerate(times):
                if t == T:
                    np.testing.assert_allclose(state, final[ids], atol=1e-10, rtol=0)
                means[:, i] = state.mean(axis=(2, 3))
                if i+1 < len(times):
                    state = advance(state, 0., 0., incoming(t))
            native, invader = means.transpose(2, 0, 1)
            assert np.isfinite(means).all()
            ok = (native >= .65) & (invader <= .05)
            for j, (removal, planting) in enumerate(group):
                crossings = times[invader[j] > .05]
                rows.append(dict(n=n, dt=dt, loss=loss, pulse=amplitude,
                    removal=removal, planting=planting, W=w, J=costs[ids[j]],
                    short=ok[j,times<=w+horizon].all(), terminal=ok[j,times>=T].all(),
                    full=ok[j].all(), at_stop=ok[j,0],
                    first_v=crossings[0] if crossings.size else np.nan,
                    peak_v=invader[j].max(), peak_time=times[invader[j].argmax()],
                    v_T=invader[j,times==T].item(), min_u=native[j].min()))
    frame = pd.DataFrame(rows)
    assert len(frame) == len(index) and not frame.duplicated(["removal","planting"]).any()
    assert (frame.loc[frame.full, ["short", "terminal"]]).all().all()
    return frame


def report(frame):
    results = {}
    for rule in ("short", "terminal", "both", "full"):
        passed = frame.short & frame.terminal if rule == "both" else frame[rule]
        results[rule] = int(passed.sum())
        if passed.any():
            best = frame.loc[passed].nsmallest(1, "J").iloc[0]
            results[rule+"_best"] = (best.removal, best.planting, round(best.J, 6))
    print(frame.iloc[0][["loss","pulse","n"]].to_dict(),results,flush=True)


def check_horizons():
    results = []
    for h in (5, 20):
        frame = simulate(.30, 0., horizon=h)
        report(frame)
        results.append(frame.assign(H=h))
    pd.concat(results, ignore_index=True).to_csv(OUT/"assessment_other_horizons.csv",index=False)


def main():
    scenarios = []
    for loss, pulse in [(0.425,.125),(.425,0.),(.30,.125),(.30,0.)]:
        frame = simulate(loss,pulse)
        report(frame)
        scenarios.append(frame)
    baseline = scenarios[-1]
    late_failures = baseline[baseline.short & ~baseline.full]
    assert late_failures.first_v.notna().all()
    print(late_failures.groupby("W").first_v.agg(["size","min","median","max"]))
    print("Crossings before T:", (late_failures.first_v<T).sum())
    early = eligible_early()
    assert len(early) == 25
    for loss in [.30,.425]:
        for pulse in [0.,.05,.10,.125,.15,.20]:
            frame = simulate(loss,pulse,candidates=early)
            scenarios.append(frame)
            report(frame)
    stress = scenarios[0]
    missed = stress.loc[stress.terminal & ~stress.full, ["removal", "planting"]]
    pairs = set(missed.itertuples(index=False, name=None))
    assert len(pairs) == 225 and early.issubset(pairs)
    refined = simulate(.425,.125,32,.0625,pairs)
    report(refined)
    reference = scenarios[0].set_index(["removal","planting"])
    fine = refined.set_index(["removal","planting"])
    for rule in ("short","terminal","full"):
        assert (reference.loc[fine.index,rule] == fine[rule]).all()
    results = pd.concat([*scenarios,refined],ignore_index=True)
    results = results.drop_duplicates(["n","dt","loss","pulse","removal","planting"])
    dest = OUT/"assessment_windows.csv"
    temp = dest.with_suffix(".tmp")
    results.to_csv(temp,index=False)
    temp.replace(dest)
    check_horizons()


if __name__ == "__main__":
    main()
