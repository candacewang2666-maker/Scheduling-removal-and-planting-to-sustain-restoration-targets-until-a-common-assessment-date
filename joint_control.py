"""Separate mowing and native planting, then enumerate equal-budget policies."""

import csv
from dataclasses import dataclass
from itertools import product
from math import comb, sqrt

import numpy as np
from scipy.fft import dctn, idctn

from independent_verification import ACTIVE, RATE, ROOT, SLOT, SLOTS, model_geometry

FOLLOWUP_INPUTS = (0., .001)
CHECKPOINTS = (0., 1., 5., 10.)
TARGETS = tuple(product((.65, .70, .72, .80), (.01, .03, .05, .10)))
LOG_TARGETS = {(.70, .01), (.70, .05), (.65, .05)}
EARLY = "1"*ACTIVE + "0"*(SLOTS-ACTIVE)


@dataclass(frozen=True)
class Ecology:
    native_loss: float = .50
    planting: float = .40
    removal: float = .20
    invader_loss: float = .30


BASE_ECOLOGY = Ecology()


def solver(grid_size, dt, ecology=BASE_ECOLOGY, *, geometry=model_geometry):
    if not (0 < ecology.native_loss < 2 and ecology.planting >= 0 and ecology.removal >= 0):
        raise ValueError("Expected positive native growth slack and nonnegative intervention effects.")
    _, eigenvalues, _, habitat, start = geometry(grid_size)
    heat_factor = np.exp(.1*dt/2*(eigenvalues[:, None]+eigenvalues[None, :]))

    def heat(fields):
        return idctn(dctn(fields, axes=(-2, -1), norm="ortho")*heat_factor,
                    axes=(-2, -1), norm="ortho")

    def advance(fields, removal, planting, incoming):
        def reaction(state):
            native, invader = state[:, 0], state[:, 1]
            free = habitat*(1-native-invader)
            return np.stack((
                native*(2*free-ecology.native_loss) + ecology.planting*planting*free,
                invader*(1.5*free-ecology.invader_loss-ecology.removal*removal) + incoming*free,
            ), axis=1)

        half = heat(fields)
        k1 = reaction(half)
        k2 = reaction(half + dt/2*k1)
        k3 = reaction(half + dt/2*k2)
        k4 = reaction(half + dt*k3)
        return heat(half + dt/6*(k1 + 2*k2 + 2*k3 + k4))

    assert np.allclose(heat(np.ones_like(start)), 1, atol=1e-13, rtol=0)
    assert np.allclose(heat(start).mean((1, 2)), start.mean((1, 2)), atol=1e-13, rtol=0)
    vacant = np.zeros_like(start)[None]
    assert np.all((advance(vacant, 0, RATE, 0)[:, 0] > 0) == (ecology.planting > 0))
    assert np.all(advance(vacant, 0, 0, .001)[:, 1] > 0)
    assert np.allclose(advance(vacant, RATE, 0, 0), vacant, atol=1e-13, rtol=0)
    return start[None], advance


def check_capacity(state):
    if state.min() < -1e-12 or state.sum(1).max() > 1+1e-12:
        raise ValueError("Discrete densities left the nonnegative capacity region.")


def control(bits):
    return RATE*np.array([s[-1] == "1" for s in bits])[:, None, None]


def simulate(grid_size, dt, candidates=None, ecology=BASE_ECOLOGY):
    start, advance = solver(grid_size, dt, ecology)
    prefixes, burden, state, cap = treat(start, advance, dt, candidates, ecology)
    equilibrium = 1-ecology.native_loss/2
    recovery = {}
    for incoming in FOLLOWUP_INPUTS:
        followup = state.copy()
        outcomes = [followup.mean((2, 3))]
        time_step = 0
        for delay in CHECKPOINTS[1:]:
            step = round(delay/dt)
            assert np.isclose(step*dt, delay)
            for _ in range(time_step, step):
                followup = advance(followup, 0., 0., incoming)
            time_step = step
            check_capacity(followup)
            upper = equilibrium/(1-(1-equilibrium/cap)*np.exp(-(2-ecology.native_loss)*delay))
            if followup[:, 0].max() > upper+1e-6:
                raise ValueError("Native density exceeded the analytic follow-up cap.")
            outcomes.append(followup.mean((2, 3)))
        recovery[incoming] = np.array(outcomes).transpose(1, 0, 2)
        if candidates is None:
            print(f"停治后情景外来输入 {incoming:.3f} 完成", flush=True)
    return prefixes, burden, recovery


def treat(state, advance, dt, candidates, ecology=BASE_ECOLOGY, *, observe_slot=None):
    prefixes = [("", "")]
    burden = np.zeros(1)
    steps = round(SLOT/dt)
    assert np.isclose(steps*dt, SLOT)
    for slot in range(1, SLOTS+1):
        eligible = None if candidates is None else {(m[:slot], p[:slot]) for m, p in candidates}
        branches = []
        for i, pair in enumerate(prefixes):
            for bits in product("01", repeat=2):
                new = tuple(prefix+bit for prefix, bit in zip(pair, bits, strict=True))
                if eligible is not None:
                    allowed = new in eligible
                else:
                    allowed = all(0 <= ACTIVE-word.count("1") <= SLOTS-slot for word in new)
                if allowed:
                    branches.append((i, new))
        parents, prefixes = zip(*branches, strict=True)
        state, burden = state[list(parents)], burden[list(parents)]
        removal, planting = map(control, zip(*prefixes, strict=True))
        previous = state[:, 1].mean((1, 2))
        for _ in range(steps):
            state = advance(state, removal, planting, 0.)
            following = state[:, 1].mean((1, 2))
            burden += dt*(previous+following)/2
            previous = following
        check_capacity(state)
        if observe_slot is not None:
            observe_slot(slot, prefixes, state)
        if candidates is None:
            print(f"治理时段 {slot}/{SLOTS} 完成；共享日程前缀 {len(prefixes):,} 个", flush=True)

    strength = ecology.planting*RATE
    linear = 2-ecology.native_loss-strength
    cap = max((linear + sqrt(linear**2+8*strength))/4, .3)
    if state[:, 0].max() > cap+1e-6:
        raise ValueError("Native density exceeded the analytic treatment cap.")
    return prefixes, burden, state, cap


def main():
    schedules, burden, recovery = simulate(16, .125)
    assert len(schedules) == len(set(schedules)) == comb(SLOTS, ACTIVE)**2
    assert all(m.count("1") == p.count("1") == ACTIVE for m, p in schedules)
    synchronized = np.array([m == p for m, p in schedules])
    early_removal = np.array([m == EARLY for m, _ in schedules])
    single_crew = np.array([not any(a == b == "1" for a, b in zip(m, p, strict=True))
                            for m, p in schedules])
    assert synchronized.sum() == early_removal.sum() == single_crew.sum() == comb(SLOTS, ACTIVE)
    policies = {
        "synchronized": synchronized,
        "fixed_early_removal": early_removal,
        "no_simultaneous_operations": single_crew,
        "separate": np.ones(len(schedules), dtype=bool),
    }
    order = np.argsort(burden, kind="stable")
    checked = {(EARLY, EARLY)}
    columns = ("post_control_incoming", "checkpoints", "native_min", "invader_max",
               "policy", "n_candidates", "n_feasible", "mowing", "planting",
               "burden", "achieved_native_min", "achieved_invader_max")
    with (ROOT/"joint_control_summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for incoming, trajectories in recovery.items():
            for indexes in (slice(0, 1), slice(None)):
                minimum = trajectories[:, indexes, 0].min(1)
                maximum = trajectories[:, indexes, 1].max(1)
                window = "withdrawal" if indexes.stop == 1 else "each_checkpoint"
                for target, ceiling in TARGETS:
                    eligible = (minimum >= target) & (maximum <= ceiling)
                    for policy, candidates in policies.items():
                        feasible = order[(eligible & candidates)[order]]
                        fields = (incoming, window, target, ceiling, policy,
                                  int(candidates.sum()), len(feasible))
                        if not len(feasible):
                            writer.writerow((*fields, "", "", "", "", ""))
                            if (target, ceiling) in LOG_TARGETS:
                                print(f"{incoming:.3f} ｜{window} ｜目标 {target:.2f}/{ceiling:.2f} ｜"
                                      f"{policy} ｜0 个可行", flush=True)
                            continue
                        winner = feasible[0]
                        checked.update(schedules[i] for i in feasible[:3])
                        writer.writerow((*fields, *schedules[winner], burden[winner],
                                         minimum[winner], maximum[winner]))
                        if (target, ceiling) in LOG_TARGETS:
                            print(f"{incoming:.3f} ｜{window} ｜目标 {target:.2f}/{ceiling:.2f} ｜"
                                  f"{policy} ｜{len(feasible)} 个可行 ｜{schedules[winner]} ｜"
                                  f"入侵负担 {burden[winner]:.5f}", flush=True)

    with (ROOT/"joint_control_schedules.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("incoming", "mowing", "planting", "burden",
                         *(f"{species}_delay_{delay:g}" for delay in CHECKPOINTS
                           for species in ("native", "invader"))))
        for incoming, trajectories in recovery.items():
            for schedule, objective, values in zip(schedules, burden, trajectories, strict=True):
                writer.writerow((incoming, *schedule, objective, *values.ravel()))

    fine_schedules, fine_burden, fine_recovery = simulate(32, .0625, checked)
    coarse_idx = [schedules.index(s) for s in fine_schedules]
    with (ROOT/"joint_control_grid_check.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("mowing", "planting", "max_density_difference", "fine_burden",
                         "burden_difference", "changed_feasibility_checks"))
        for fine_idx, (schedule, coarse) in enumerate(zip(fine_schedules, coarse_idx, strict=True)):
            density_error = max(np.abs(fine_recovery[incoming][fine_idx]
                                      - recovery[incoming][coarse]).max() for incoming in recovery)
            changes = 0
            for incoming in recovery:
                for a in (slice(0, 1), slice(None)):
                    new, old = fine_recovery[incoming][fine_idx, a], recovery[incoming][coarse, a]
                    for target, cap in TARGETS:
                        changes += ((new[:, 0].min() >= target and new[:, 1].max() <= cap)
                                    != (old[:, 0].min() >= target and old[:, 1].max() <= cap))
            writer.writerow((*schedule, density_error, fine_burden[fine_idx],
                             abs(fine_burden[fine_idx]-burden[coarse]), changes))
    print(f"加密复算了 {len(fine_schedules)} 个进入各比较前三位的日程。", flush=True)


if __name__ == "__main__":
    main()
