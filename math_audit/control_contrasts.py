"""Compare early and late clearing while holding each planting sequence fixed."""

import csv
from itertools import product
from pathlib import Path

from joint_control import BASE_ECOLOGY, SLOT
from joint_control_frontier import INVADER_MAX, NATIVE_MIN
from joint_control_timing import DEADLINE, end_times, follow

CANDIDATES = tuple(product(("11110000", "00001111"), ("00001111", "10011100")))
HORIZON = 10


def run(grid, dt):
    advance, ends, costs = end_times(grid, dt, BASE_ECOLOGY, CANDIDATES)
    for slot, (pairs, states) in sorted(ends.items()):
        withdrawal = slot * SLOT
        offset = round((DEADLINE - withdrawal) / dt)
        duration = round(HORIZON / dt)
        means = follow(states, advance, dt, offset + duration, 0.)
        for pair, path in zip(pairs, means, strict=True):
            native_min, invader_max = path.min(axis=0)[0], path.max(axis=0)[1]
            yield (grid, dt, *pair, withdrawal, costs[pair], native_min, invader_max,
                   native_min >= NATIVE_MIN and invader_max <= INVADER_MAX)


def main():
    rows = [row for grid, dt in ((16, .125), (32, .0625)) for row in run(grid, dt)]
    path = Path(__file__).with_name("control_contrasts.csv")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("grid", "dt", "mowing", "planting", "last_action", "burden",
                         "native_min_full", "invader_max_full", "pass_full"))
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
