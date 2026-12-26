"""Compare follow-up from a common date or each schedule's last action."""

import argparse
import csv
from dataclasses import replace
from math import comb
from pathlib import Path

import numpy as np

from joint_control import ACTIVE, BASE_ECOLOGY, ROOT, SLOT, SLOTS, solver, treat
from joint_control_frontier import INVADER_MAX, NATIVE_MIN
from joint_control_robust import worst_ecology

DEADLINE = SLOT * SLOTS
HORIZONS = (5, 10, 20)
ALPHA_RATIO = .75
RATE_CASES = (.35, .30, .25)
PRESSURE = .001
REPRESENTATIVES = (
    ("11110000", "11110000"), ("00001111", "10011100"),
    ("11110000", "11100100"), ("00001111", "00011110"),
)


def well_mixed(_):
    from independent_verification import model_geometry

    _, _, _, habitat, initial = model_geometry(16)
    return None, np.zeros(1), None, habitat.mean().reshape(1, 1), initial.mean((1, 2), keepdims=True)


def end_times(grid, dt, ecology, candidates=None, **solver_options):
    start, advance = solver(grid, dt, ecology, **solver_options)
    stopped = {}

    def save_last_actions(slot, prefixes, states):
        finished = [i for i, (m, b) in enumerate(prefixes)
                    if m.count("1") == b.count("1") == ACTIVE and (m[-1] == "1" or b[-1] == "1")]
        if finished:
            stopped[slot] = ([(m.ljust(SLOTS, "0"), b.ljust(SLOTS, "0"))
                              for m, b in (prefixes[i] for i in finished)], states[finished])

    pairs, cost, _, _ = treat(start, advance, dt, candidates, ecology, observe_slot=save_last_actions)
    captured = {pair for group, _ in stopped.values() for pair in group}
    if captured != set(pairs) or sum(len(group) for group, _ in stopped.values()) != len(pairs):
        raise ValueError("Each schedule must have exactly one last action.")
    return advance, stopped, dict(zip(pairs, cost, strict=True))


def follow(initial, advance, dt, steps, incoming, delay=0):
    state = initial
    means = np.empty((len(initial), steps + 1, 2))
    means[:, 0] = initial.mean((2, 3))
    for step in range(steps):
        state = advance(state, 0., 0., incoming if step >= delay else 0.)
        means[:, step + 1] = state.mean((2, 3))
    return means


def failures(means, dt):
    native = means[:, :, 0] < NATIVE_MIN
    invasion = means[:, :, 1] > INVADER_MAX
    failed = native | invasion
    ever = failed.any(axis=1)
    indices = failed.argmax(axis=1)
    row = np.arange(len(means))
    cause = np.where(native[row, indices], np.where(invasion[row, indices], "both", "native"), "invader")
    return np.where(ever, indices * dt, np.nan), np.where(ever, cause, "censored")


def comparison(grid, dt, ecology, candidates=None, *, space=True, pressure=False, horizons=HORIZONS):
    options = {} if space else {"geometry": well_mixed}
    advance, stopped, nominal = end_times(grid, dt, ecology, candidates, **options)
    growth = ALPHA_RATIO * ecology.native_loss - ecology.invader_loss
    entries = {}
    for slot, (pairs, initial) in stopped.items():
        stop_time = slot * SLOT
        offset = round((DEADLINE - stop_time) / dt)
        steps = offset + round(max(horizons) / dt)
        zero = follow(initial, advance, dt, steps, 0.)
        scenarios = {"none": zero}
        if pressure:
            scenarios["from_last_action"] = follow(initial, advance, dt, steps, PRESSURE)
            scenarios["from_project_date"] = (follow(initial, advance, dt, steps, PRESSURE, offset)
                                              if offset else scenarios["from_last_action"])
        for exposure, path in scenarios.items():
            burden = np.array([nominal[pair] for pair in pairs])
            if offset and exposure == "from_last_action":
                change = path[:, :offset + 1, 1] - zero[:, :offset + 1, 1]
                burden += dt * ((change[:, :-1] + change[:, 1:]) * .5).sum(axis=1)
            for clock, baseline in (("last_action", 0), ("project_date", offset)):
                for horizon in horizons:
                    span = path[:, baseline:baseline + round(horizon / dt) + 1]
                    checks = np.array(sorted({0, round(1 / dt), round(5 / dt), round(horizon / dt)}))
                    first, cause = failures(span, dt)
                    dual = (span[:, :, 0] >= NATIVE_MIN) & (span[:, :, 1] <= INVADER_MAX)
                    sampled = dual[:, checks].all(axis=1)
                    continuous = np.isnan(first)
                    if exposure == "none":
                        u0, v0 = span[:, 0].T
                        cutoff = INVADER_MAX * (u0 / NATIVE_MIN)**ALPHA_RATIO * np.exp(-growth * horizon)
                        rejected = v0 > cutoff + 1e-10
                        if not space:
                            identity = (np.log(span[:, -1, 1] / v0)
                                        - ALPHA_RATIO * np.log(span[:, -1, 0] / u0))
                            np.testing.assert_allclose(identity, growth * horizon, atol=1e-6, rtol=0)
                            if np.any(rejected & sampled):
                                raise ValueError("The homogeneous necessary condition rejected a feasible schedule.")
                    else:
                        rejected = np.zeros(len(sampled), dtype=bool)
                    entries.setdefault((exposure, clock, horizon), []).extend(
                        (pair, stop_time, value, passed, kept, at_start, rejected_by_rule, breach, which)
                        for pair, value, passed, kept, at_start, rejected_by_rule, breach, which in zip(
                            pairs, burden, sampled, continuous, dual[:, 0], rejected, first, cause, strict=True))
    return entries


def summarize(grid, dt, space, ecology, entries, radius=0.):
    for (exposure, clock, horizon), records in entries.items():
        sampled = [row for row in records if row[3]]
        kept = [row for row in records if row[4]]
        best = min(sampled, key=lambda row: (row[2], row[0]), default=None)
        full = min(kept, key=lambda row: (row[2], row[0]), default=None)
        selection = ("", "", "", "") if best is None else (*best[0], best[1], best[2])
        robust_selection = ("", "", "", "") if full is None else (*full[0], full[1], full[2])
        yield (grid, dt, "spatial" if space else "well_mixed", ecology.invader_loss, radius,
               ALPHA_RATIO * ecology.native_loss - ecology.invader_loss, exposure, clock, horizon,
               len(records), sum(row[5] for row in records), len(sampled), len(kept),
               sum(row[6] for row in records), sum(row[3] and row[6] for row in records),
               *selection, *robust_selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "joint_control_timing.csv")
    args = parser.parse_args()
    table = []
    for space, grid in ((False, 1), (True, 16)):
        for loss in RATE_CASES:
            ecology = replace(BASE_ECOLOGY, invader_loss=loss)
            entries = comparison(grid, .125, ecology, space=space, pressure=space and loss == .30)
            if any(len(records) != comb(SLOTS, ACTIVE)**2 for records in entries.values()):
                raise ValueError("The comparison must include every equal-budget schedule.")
            table.extend(summarize(grid, .125, space, ecology, entries))
            print(f"Completed {'spatial' if space else 'well mixed'} at invader loss {loss:g}", flush=True)

    for radius in (.025, .05):
        ecology = worst_ecology(radius)
        entries = comparison(16, .125, ecology, pressure=True, horizons=(10,))
        table.extend(summarize(16, .125, True, ecology, entries, radius))
        print(f"Completed both origins at adverse parameter radius {radius:g}", flush=True)

    fine = comparison(32, .0625, BASE_ECOLOGY, REPRESENTATIVES, pressure=True, horizons=(10, 35))
    table.extend(summarize(32, .0625, True, BASE_ECOLOGY, fine))
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("grid", "dt", "geometry", "invader_loss", "adverse_radius", "baseline_rebound_rate",
                         "exposure", "followup_origin", "horizon", "n_schedules", "n_pass_at_origin",
                         "n_pass_checkpoints", "n_pass_all_steps", "n_rejected_by_rule",
                         "n_pass_checkpoints_rejected_by_rule", "mowing", "planting",
                         "last_action", "burden", "all_step_mowing", "all_step_planting",
                         "all_step_last_action", "all_step_burden"))
        writer.writerows(table)
    for exposure, pair in (("none", REPRESENTATIVES[0]), ("from_last_action", REPRESENTATIVES[2])):
        record = next(row for row in fine[(exposure, "last_action", 35)] if row[0] == pair)
        print(f"Fine grid first failure: {pair}, {record[7]:g} units after last action ({record[8]})",
              flush=True)


if __name__ == "__main__":
    main()
