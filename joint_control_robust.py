"""Compare exit-only acceptance and robust follow-up under joint uncertainty."""

import csv
from math import comb

import numpy as np

from joint_control import ACTIVE, CHECKPOINTS, ROOT, SLOTS, Ecology, solver, treat
from joint_control_frontier import INVADER_MAX, NATIVE_MIN, margins


PRESSURES = (0., .0005, .001)
RADII = (0., .025, .05, .075, .1, .15, .2, .25, .5, 1.)


def is_feasible(row, delays):
    return all(float(row[f"native_delay_{t:g}"]) >= NATIVE_MIN
               and float(row[f"invader_delay_{t:g}"]) <= INVADER_MAX for t in delays)


def overlap(pair):
    return sum(m == b == "1" for m, b in zip(*pair, strict=True))


def worst_ecology(radius):
    return Ecology(native_loss=.5 + .05*radius,
                   planting=.4 - .1*radius,
                   removal=.2 - .05*radius)


def main():
    with (ROOT / "joint_control_schedules.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if float(r["incoming"]) == 0.]
    by_schedule = {(r["mowing"], r["planting"]): r for r in rows}
    if len(by_schedule) != len(rows) or len(rows) != comb(SLOTS, ACTIVE)**2:
        raise ValueError("The full nominal schedule archive is required. Run joint_control.py.")

    shortlisted = {pair for pair, row in by_schedule.items() if is_feasible(row, CHECKPOINTS)}
    # On the finer grid include nearby nominal failures as a check against coarse pruning.
    fine_shortlist = {pair for pair, row in by_schedule.items()
                      if min(min(float(row[f"native_delay_{t:g}"]) - NATIVE_MIN,
                                 INVADER_MAX - float(row[f"invader_delay_{t:g}"]))
                             for t in CHECKPOINTS) >= -.001}
    for cap in range(ACTIVE + 1):
        candidates = [r for pair, r in by_schedule.items() if overlap(pair) <= cap]
        at_exit = [r for r in candidates if is_feasible(r, (0.,))]
        across_followup = [r for r in at_exit if is_feasible(r, CHECKPOINTS)]
        best = min(at_exit, key=lambda r: float(r["burden"]))
        print(f"并行上限 {cap} | 停治时达标 {len(at_exit):,} | 四次达标 {len(across_followup)}"
              f" | 停治时最优 {best['mowing']}/{best['planting']}", flush=True)

    output = []
    for grid, dt, candidates in ((16, .125, shortlisted), (32, .0625, fine_shortlist)):
        print(f"{grid}×{grid} | 核验候选 {len(candidates)}", flush=True)
        previous = {}
        for radius in RADII:
            ecology = worst_ecology(radius)
            start, advance = solver(grid, dt, ecology)
            schedules, burden, end, _ = treat(start, advance, dt, candidates, ecology)
            counts = []
            for pressure in PRESSURES:
                followup_margin = margins(end, advance, dt, np.full(len(end), pressure))[:, 1]
                eligible = followup_margin >= 0
                if pressure in previous:
                    if np.any(eligible & ~previous[pressure]):
                        raise ValueError("A schedule became feasible at a more adverse corner.")
                previous[pressure] = eligible
                counts.append(int(eligible.sum()))
                for cap in range(ACTIVE + 1):
                    feasible = [i for i, pair in enumerate(schedules) if eligible[i] and overlap(pair) <= cap]
                    best = min(feasible, key=lambda i: burden[i], default=None)
                    selection = ("", "", "", "", "") if best is None else (
                        *schedules[best], burden[best], followup_margin[best],
                        by_schedule[schedules[best]]["burden"])
                    output.append((grid, dt, radius, pressure, cap, len(feasible), *selection))
            if counts != sorted(counts, reverse=True):
                raise ValueError("More schedules passed at higher external pressure.")
            print(f"不确定性尺度 {radius:.3f} | 三个压力上限下达标数 {counts}", flush=True)

    with (ROOT / "joint_control_robust.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("grid", "dt", "uncertainty_radius", "pressure_bound", "parallel_cap",
                         "n_feasible", "mowing", "planting", "worst_burden", "worst_margin",
                         "nominal_burden"))
        writer.writerows(output)


if __name__ == "__main__":
    main()
