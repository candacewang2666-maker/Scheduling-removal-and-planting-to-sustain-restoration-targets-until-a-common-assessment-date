"""Compute the pressure limits of the feasible mowing–planting schedules."""

import csv
from math import comb

import numpy as np

from joint_control import ACTIVE, CHECKPOINTS, ROOT, SLOTS, check_capacity, solver, treat

NATIVE_MIN, INVADER_MAX = .65, .05
UPPER_INPUT = .006
REFINEMENTS = 23


def margins(start, advance, dt, inputs):
    state = start.copy()
    sampled = {round(delay/dt) for delay in CHECKPOINTS}
    means = state.mean((2, 3))
    by_checkpoint = np.minimum(means[:, 0]-NATIVE_MIN, INVADER_MAX-means[:, 1])
    by_step = by_checkpoint.copy()
    for step in range(1, max(sampled)+1):
        state = advance(state, 0., 0., inputs[:, None, None])
        means = state.mean((2, 3))
        current = np.minimum(means[:, 0]-NATIVE_MIN, INVADER_MAX-means[:, 1])
        by_step = np.minimum(by_step, current)
        if step in sampled:
            by_checkpoint = np.minimum(by_checkpoint, current)
    check_capacity(state)
    return np.column_stack((by_checkpoint, by_step))


def pressure_limits(start, advance, dt):
    n = len(start)
    admissible = margins(start, advance, dt, np.zeros(n)) >= 0
    if np.any(margins(start, advance, dt, np.full(n, UPPER_INPUT)) >= 0):
        raise ValueError("The upper pressure bound does not bracket all limits.")
    # Concatenate two copies so both definitions are bisected in a single solve.
    repeated = np.concatenate((start, start), axis=0)
    checkpoints = np.repeat([0, 1], n)
    low, high = np.zeros(2*n), np.full(2*n, UPPER_INPUT)
    for _ in range(REFINEMENTS):
        midpoint = (low+high)/2
        result = margins(repeated, advance, dt, midpoint)
        feasible = result[np.arange(2*n), checkpoints] >= 0
        low = np.where(feasible, midpoint, low)
        high = np.where(feasible, high, midpoint)
    return np.where(admissible, low.reshape(2, n).T, np.nan)


def main():
    schedule_file = ROOT/"joint_control_schedules.csv"
    with schedule_file.open() as file:
        zero = [r for r in csv.DictReader(file) if float(r["incoming"]) == 0.]
    pairs = {(r["mowing"], r["planting"]) for r in zero}
    if len(zero) != comb(SLOTS, ACTIVE)**2 or len(pairs) != len(zero):
        raise ValueError("Run joint_control.py to generate the full zero-input time series.")
    coarse = {
        (r["mowing"], r["planting"]): float(r["burden"])
        for r in zero if all(float(r[f"native_delay_{t:g}"]) >= NATIVE_MIN
                             and float(r[f"invader_delay_{t:g}"]) <= INVADER_MAX for t in CHECKPOINTS)
    }
    if not coarse:
        raise ValueError("No day pair meets the baseline follow-up requirements.")

    capacities = range(ACTIVE+1)
    frontier = []
    with (ROOT/"joint_control_pressure.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("grid_size", "dt", "mowing", "planting", "parallel_slots", "burden",
                         "max_input_checkpoints", "max_input_every_step"))
        for grid_size, dt in ((16, .125), (32, .0625)):
            start, advance = solver(grid_size, dt)
            schedules, burden, end, _ = treat(start, advance, dt, coarse)
            pressure = pressure_limits(end, advance, dt)
            overlaps = np.array([sum(m == p == "1" for m, p in zip(*pair, strict=True))
                                 for pair in schedules])
            if grid_size == 16:
                assert np.allclose(burden, [coarse[pair] for pair in schedules], atol=1e-10, rtol=0)
                assert np.isfinite(pressure[:, 0]).all()
            for pair, slots, cost, limits in zip(schedules, overlaps, burden, pressure, strict=True):
                writer.writerow((grid_size, dt, *pair, slots, cost,
                                 *("" if np.isnan(x) else x for x in limits)))
            for k in capacities:
                qualified = np.flatnonzero((overlaps <= k) & np.isfinite(pressure[:, 0]))
                if not len(qualified):
                    print(f"{grid_size}×{grid_size} ｜最多并行 {k} 段 ｜零压力亦无可行日程", flush=True)
                    continue
                point = qualified[np.argmax(pressure[qualified, 0])]
                print(f"{grid_size}×{grid_size} ｜最多并行 {k} 段 ｜压力上限 {pressure[point,0]:.8f}"
                      f" ｜清除／补植 {schedules[point]}", flush=True)
                if grid_size != 16:
                    continue
                # The winner is constant between consecutive feasible pressure limits.
                edges = np.r_[0., np.unique(pressure[qualified, 0])]
                for left, right in zip(edges[:-1], edges[1:], strict=True):
                    feasible = qualified[pressure[qualified, 0] >= right]
                    best = feasible[np.argmin(burden[feasible])]
                    frontier.append((k, left, right, int(len(feasible)), *schedules[best], burden[best]))
            mismatch = np.nanmax(np.abs(pressure[:, 0]-pressure[:, 1]))
            print(f"四时点与逐时间步的最大阈值差：{mismatch:.3g}", flush=True)

    with (ROOT/"joint_control_frontier.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("parallel_cap", "input_left", "input_right", "feasible_schedules",
                         "mowing", "planting", "minimum_burden"))
        writer.writerows(frontier)


if __name__ == "__main__":
    main()
