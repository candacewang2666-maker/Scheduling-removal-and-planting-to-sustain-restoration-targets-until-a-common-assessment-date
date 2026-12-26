"""Vary the rebound environment while holding each last-action state fixed."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from joint_control import BASE_ECOLOGY, SLOT, solver
from joint_control_timing import DEADLINE, end_times, follow


def main():
    dt, horizon = .125, 10
    advance, end_states, nominal_burden = end_times(16, dt, BASE_ECOLOGY)
    rows = []
    for loss in (.35, .30, .25):
        rate = .75*BASE_ECOLOGY.native_loss - loss
        alternative = solver(16, dt, replace(BASE_ECOLOGY, invader_loss=loss))[1]
        successes = {"project_date": [], "last_action": [], "both": []}
        for slot, (pairs, initial) in end_states.items():
            offset = round((DEADLINE - slot*SLOT)/dt)
            steps = round(horizon/dt)
            path = follow(initial, alternative, dt, offset+steps, 0.)
            burden = np.array([nominal_burden[pair] for pair in pairs])
            if offset and loss != BASE_ECOLOGY.invader_loss:
                reference = follow(initial, advance, dt, offset, 0.)
                difference = path[:, :offset+1, 1] - reference[:, :, 1]
                burden += dt * ((difference[:, :-1]+difference[:, 1:])*.5).sum(axis=1)
            acceptable = (path[:, :, 0] >= .65) & (path[:, :, 1] <= .05)
            calendar = acceptable[:, offset:offset+steps+1].all(axis=1)
            withdrawal = acceptable[:, :steps+1].all(axis=1)
            for origin, passed in (("project_date", calendar), ("last_action", withdrawal),
                                   ("both", calendar & withdrawal)):
                successes[origin].extend((float(burden[index]), pairs[index])
                                         for index in np.flatnonzero(passed))
        for origin, records in successes.items():
            cost, pair = min(records, default=("", ("", "")))
            rows.append((rate, origin, len(records), *pair, cost))
        print(f"r={rate:.3f}", {origin: len(records) for origin, records in successes.items()}, flush=True)
    nominal = {origin: n for rate, origin, n, *_ in rows if np.isclose(rate, .075)}
    assert nominal == {"project_date": 14, "last_action": 331, "both": 14}
    with (Path(__file__).parent / "rebound_design_results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("post_withdrawal_r", "origin", "n_pass", "mowing", "planting", "J"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
