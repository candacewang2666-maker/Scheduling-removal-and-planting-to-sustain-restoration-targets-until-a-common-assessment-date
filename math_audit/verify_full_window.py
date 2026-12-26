"""Enumerate feasibility from last action through the end of project follow-up."""

import argparse
import csv
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

from joint_control import ACTIVE, BASE_ECOLOGY, ROOT, SLOT, SLOTS
from joint_control_frontier import INVADER_MAX, NATIVE_MIN
from joint_control_robust import worst_ecology
from joint_control_timing import DEADLINE, HORIZONS, PRESSURE, end_times, follow

OUTPUT = Path(__file__).parent / "full_window_results.csv"
RULES = ("project_date", "last_action", "both", "full")
BASE_THRESHOLDS = (NATIVE_MIN, INVADER_MAX)
SENSITIVITY = tuple(product((.645, .65, .655), (.048, .049, .0495, .05, .0505, .052)))


def passes(path, offset, steps, native, invader):
    ok = (path[:, :, 0] >= native) & (path[:, :, 1] <= invader)
    calendar = ok[:, offset:offset + steps + 1].all(axis=1)
    withdrawal = ok[:, :steps + 1].all(axis=1)
    full = ok[:, :offset + steps + 1].all(axis=1)
    both = calendar & withdrawal
    assert not np.any(full & ~both)
    if offset <= steps:
        np.testing.assert_array_equal(both, full)
    return calendar, withdrawal, both, full


def simulate(grid, dt, radius):
    ecology = BASE_ECOLOGY if radius == 0 else worst_ecology(radius)
    advance, stopped, costs = end_times(grid, dt, ecology)
    assert len(costs) == comb(SLOTS, ACTIVE)**2 == 4900
    coverage = {}
    for slot, (pairs, initial) in stopped.items():
        w = slot*SLOT
        offset = round((DEADLINE-w)/dt)
        horizons = HORIZONS if radius == 0 else (10,)
        steps = offset + round(max(horizons)/dt)
        zero = follow(initial, advance, dt, steps, 0.)
        early = follow(initial, advance, dt, steps, PRESSURE)
        late = follow(initial, advance, dt, steps, PRESSURE, offset) if offset else early
        for exposure, path in (("none", zero), ("from_last_action", early), ("from_project_date", late)):
            burden = np.array([costs[pair] for pair in pairs])
            if offset and exposure == "from_last_action":
                change = path[:, :offset+1, 1] - zero[:, :offset+1, 1]
                burden += dt*((change[:, :-1] + change[:, 1:])*.5).sum(axis=1)
            for horizon in horizons:
                thresholds = (SENSITIVITY if exposure == "none" and radius == 0 and horizon == 10
                              else (BASE_THRESHOLDS,))
                for native, invader in thresholds:
                    key = (exposure, horizon, native, invader)
                    choices = coverage.setdefault(key, {rule: {} for rule in RULES})
                    masks = passes(path, offset, round(horizon/dt), native, invader)
                    for rule, mask in zip(RULES, masks, strict=True):
                        choices[rule].update((pairs[i], (float(burden[i]), w))
                                             for i in np.flatnonzero(mask))
    return coverage


def summarize(grid, dt, radius, results):
    for (exposure, h, native, invader), choices in sorted(results.items()):
        dual = choices["both"]
        full = choices["full"]
        assert dual.keys() == choices["project_date"].keys() & choices["last_action"].keys()
        assert full.keys() <= dual.keys()
        removed = dual.keys() - full.keys()
        assert all(dual[pair][1] + h < DEADLINE for pair in removed)
        for rule in RULES:
            selected = choices[rule]
            ordered = sorted(selected, key=lambda pair: (selected[pair][0], pair))
            details = ("", "", "", "")
            if ordered:
                best = ordered[0]
                cost, w = selected[best]
                details = (*best, w, cost)
            yield (grid, dt, radius, exposure, h, native, invader, rule,
                   len(selected), len(removed), sum(w + h < DEADLINE for _, w in selected.values()),
                   *details)


def check_archived(coverage):
    with (ROOT / "joint_control_decision_summary.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = (row["exposure"], 10, *BASE_THRESHOLDS)
            selected = coverage[key][row["requirement"]]
            assert len(selected) == int(row["n_feasible"])
            best = min(selected, key=lambda pair: (selected[pair][0], pair), default=None)
            if best:
                assert best == (row["mowing"], row["planting"])
                assert abs(selected[best][0] - float(row["burden"])) < 1e-10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    toy = np.array([[[.7, .04], [.7, .04], [.7, .06], [.7, .04], [.7, .04]]])
    assert tuple(bool(mask[0]) for mask in passes(toy, 3, 1, *BASE_THRESHOLDS)) == (
        True, True, True, False)
    rows = []
    for grid, dt, radius in ((16, .125, 0.), (32, .0625, 0.),
                             (16, .125, .025), (16, .125, .05)):
        coverage = simulate(grid, dt, radius)
        if grid == 16 and radius == 0:
            check_archived(coverage)
        rows.extend(summarize(grid, dt, radius, coverage))
        print(f"Completed grid={grid}, dt={dt}, radius={radius}", flush=True)
        for h in (10,):
            print({key: [len(group[rule]) for rule in RULES] for key, group in coverage.items()
                   if key[1:] == (h, *BASE_THRESHOLDS)}, flush=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("grid", "dt", "adverse_radius", "exposure", "horizon", "native_min",
                         "invader_max", "rule", "feasible_n", "dual_only_n", "feasible_with_gap_n",
                         "mowing", "planting", "last_action", "burden"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
