"""Re-evaluate every schedule with cell-centred FV and split time integration."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
N = 36
DT = 0.025
SLOT = 6.25
END = 50
EVALUATION_TIMES = (50, 51, 52, 55, 60, 65, 70, 75)
SLOTS = 8
ACTIVE = 4
RATE = 0.8
FLOORS = (0.70, 0.80, 0.85)


def model_geometry(n):
    x = (np.arange(n) + .5) / n
    mode = np.cos(np.pi * np.outer(x, np.arange(n))) * np.sqrt(2/n)
    mode[:, 0] = 1/np.sqrt(n)
    eigenvalue = -4*n*n * np.sin(np.pi*np.arange(n)/(2*n))**2
    half_heat = np.exp(0.1 * DT / 2 * (eigenvalue[:, None] + eigenvalue[None, :]))
    xx, yy = np.meshgrid(x, x)
    habitat = .8 + .2*np.sin(np.pi*xx)*np.sin(np.pi*yy)
    state = np.stack((.1 + .2*np.sin(np.pi*xx)*np.sin(np.pi*yy),
                      .2 + .1*np.sin(2*np.pi*xx)*np.sin(2*np.pi*yy)))
    return mode, eigenvalue, half_heat, habitat, state


def reaction(field, habitat, intervention):
    native, invader = field
    open_fraction = habitat*(1-native-invader)
    return field*np.stack((2*open_fraction-.5+.4*intervention,
                           1.5*open_fraction-.3-.2*intervention))


def verify_heat(heat, state, mode, eigenvalue):
    constant = np.ones_like(state[0])
    assert np.allclose(heat(constant), constant, atol=1e-13, rtol=0)
    assert np.allclose(heat(state).mean((1, 2)), state.mean((1, 2)), atol=1e-13, rtol=0)
    test_mode = np.outer(mode[:, 2], mode[:, 3])
    expected = test_mode*np.exp(.1*DT/2*(eigenvalue[2]+eigenvalue[3]))
    assert np.allclose(heat(test_mode), expected, atol=1e-13, rtol=0)


def experiment(active):
    mode, eigenvalue, half_heat, habitat, state = model_geometry(N)

    def heat(values):
        return mode @ ((mode.T @ values @ mode)*half_heat) @ mode.T

    verify_heat(heat, state, mode, eigenvalue)
    evaluations = {round(t/DT): t for t in EVALUATION_TIMES}
    steps_per_slot = round(SLOT/DT)
    end_step = round(END/DT)
    terminal_step = round(max(EVALUATION_TIMES)/DT)
    integrand = state[1].mean()
    burden = 0.0
    snapshots = {}
    for k in range(terminal_step):
        intensity = RATE if k < end_step and k//steps_per_slot in active else 0
        fields = heat(state)
        reaction_half = reaction(fields, habitat, intensity)
        state = heat(fields + DT * reaction(fields + DT/2*reaction_half, habitat, intensity))
        if state.min() < -1e-12 or np.max(state.sum(0)) > 1+1e-12:
            raise ValueError(f"State left the feasible region at step {k+1}")
        next_integrand = state[1].mean()
        if k < end_step:
            burden += DT*(integrand+next_integrand)/2
        integrand = next_integrand
        if k+1 in evaluations:
            snapshots[evaluations[k+1]] = state.mean((1, 2))
    return burden, snapshots


def write_csv(name, columns, rows):
    with (ROOT/name).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    entries = []
    for active in combinations(range(SLOTS), ACTIVE):
        name = "".join("1" if i in active else "0" for i in range(SLOTS))
        burden, snapshots = experiment(active)
        entries.append((name, burden, snapshots))

    write_csv("verification_schedules.csv",
              ("schedule", "cumulative_invader", *(f"{s}_t{t}" for t in EVALUATION_TIMES for s in ("u", "v"))),
              [(name, burden, *(value for t in EVALUATION_TIMES for value in states[t]))
               for name, burden, states in entries])
    write_csv("verification_followup_targets.csv",
              ("time", "native_floor", "feasible_count", "winning_schedule", "lowest_burden",
               "maximum_native_density"),
              [(t, floor, len(feasible), feasible[0][0] if feasible else "",
                feasible[0][1] if feasible else "", max(row[2][t][0] for row in entries))
               for t in EVALUATION_TIMES for floor in FLOORS
               for feasible in [sorted((r for r in entries if r[2][t][0] >= floor),
                                       key=lambda r: r[1])]])
    best = min(entries, key=lambda row: row[1])
    threshold = min((r for r in entries if r[2][50][0] >= .85), key=lambda row: row[1])
    print("Unconstrained:", best[0], best[1], best[2][50], best[2][75])
    print("Target at t=50:", threshold[0], threshold[1], threshold[2][50], threshold[2][75])


if __name__ == "__main__":
    main()
