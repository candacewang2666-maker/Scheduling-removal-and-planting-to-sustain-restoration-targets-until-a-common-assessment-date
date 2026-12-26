"""Check pressure monotonicity at and around estimated thresholds on both grids."""

import csv
from pathlib import Path

import numpy as np

from joint_control import BASE_ECOLOGY, ROOT, check_capacity, solver, treat
from joint_control_frontier import CHECKPOINTS, INVADER_MAX, NATIVE_MIN, UPPER_INPUT

OUT = Path(__file__).parent / "pressure_order_results.csv"


def main():
    with (ROOT / "joint_control_schedules.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if float(row["incoming"]) == 0.]
    candidates = {(row["mowing"], row["planting"]) for row in rows
                  if min(min(float(row[f"native_delay_{delay:g}"]) - NATIVE_MIN,
                             INVADER_MAX - float(row[f"invader_delay_{delay:g}"]))
                         for delay in CHECKPOINTS) >= -.001}
    assert len(candidates) == 15
    with (ROOT / "joint_control_pressure.csv").open() as stream:
        brackets = list(csv.DictReader(stream))
    outputs = []
    for grid, dt in ((16, .125), (32, .0625)):
        state, advance = solver(grid, dt, BASE_ECOLOGY)
        schedules, _, end, _ = treat(state, advance, dt, sorted(candidates), BASE_ECOLOGY)
        limits = {(row["mowing"], row["planting"]): float(row["max_input_every_step"])
                  for row in brackets if int(row["grid_size"]) == grid}
        levels = np.broadcast_to(np.linspace(0, UPPER_INPUT, 25), (len(schedules), 25))
        centers = np.array([limits.get(pair, 0.) for pair in schedules])
        near = centers[:, None] + np.array([-1e-6, 0., 1e-6])[None, :]
        levels = np.sort(np.column_stack((levels, near.clip(0, UPPER_INPUT))), axis=1)
        values = np.repeat(end, levels.shape[1], axis=0)
        inputs = levels.reshape(-1, 1, 1)
        violation = 0.
        state_min, max_cover = float(values.min()), float(values.sum(axis=1).max())
        steps = round(10/dt)
        for _ in range(steps):
            values = advance(values, 0., 0., inputs)
            check_capacity(values)
            state_min = min(state_min, float(values.min()))
            max_cover = max(max_cover, float(values.sum(axis=1).max()))
            native, invader = values.mean((2, 3)).reshape(*levels.shape, 2).transpose(2, 0, 1)
            violation = max(violation, float(np.diff(native, axis=1).max()),
                            float(-np.diff(invader, axis=1).min()))
        assert violation <= 1e-11
        outputs.append((grid, dt, len(schedules), levels.shape[1], steps, violation, state_min, max_cover))
        print(outputs[-1], flush=True)
    with OUT.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("grid", "dt", "n_schedules", "n_pressure_inputs_per_schedule", "n_followup_steps",
                         "largest_mean_order_violation", "minimum_density", "maximum_total_density"))
        writer.writerows(outputs)


if __name__ == "__main__":
    main()
