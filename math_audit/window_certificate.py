"""Test the homogeneous, zero-input sufficient condition using only withdrawal states."""

import csv
from pathlib import Path

import numpy as np
from joint_control_timing import BASE_ECOLOGY, DEADLINE, SLOT, end_times, well_mixed

ROOT = Path(__file__).resolve().parents[1]
H, U_MIN, V_MAX = 10.0, 0.65, 0.05


def evaluate(dt, baseline):
    _, groups, _ = end_times(1, dt, BASE_ECOLOGY, geometry=well_mixed)
    p = float(well_mixed(1)[3].item())
    a = 2 * p
    beta = 0.75
    r = beta * 0.5 - 0.30
    k = 1 - 0.5 / a
    for slot, (pairs, initial) in groups.items():
        stop = slot * SLOT
        for pair, state in zip(pairs, initial, strict=True):
            u, v = state.ravel()
            logistic_h = k / (1 + (k / u - 1) * np.exp(-a * k * H))
            early_v_bound = v * max(1.0, np.exp(r * H) * (logistic_h / u) ** beta)
            early = u >= U_MIN and k - V_MAX >= U_MIN and early_v_bound <= V_MAX
            budget = np.log(V_MAX / v) + beta * np.log(u / U_MIN)
            late_gap = r * (DEADLINE - stop + H) - budget
            certified = early and late_gap > 0
            excluded = stop == DEADLINE or u < U_MIN or v > V_MAX or budget < r * H
            assert not (certified and excluded)
            screen = "split" if certified else ("excluded" if excluded else "integrate")
            early_pass, late_pass = baseline[pair]
            assert not excluded or not (early_pass and not late_pass)
            yield (
                dt,
                *pair,
                stop,
                u,
                v,
                early_v_bound,
                late_gap,
                bool(early),
                bool(certified),
                early_pass,
                late_pass,
                screen,
            )


if __name__ == "__main__":
    with (ROOT / "window_pairing.csv").open() as f:
        baseline = {
            (row["m"], row["b"]): (
                float(row["hom_W_margin"]) >= 0,
                float(row["hom_T_margin"]) >= 0,
            )
            for row in csv.DictReader(f)
        }
    with (ROOT / "math_audit/window_certificate.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "dt",
                "m",
                "b",
                "W",
                "u_W",
                "v_W",
                "early_v_upper",
                "late_exclusion_gap",
                "early_certified",
                "split_certified",
                "early_step_pass",
                "late_step_pass",
                "screen",
            )
        )
        for dt in (0.125, 0.0625):
            rows = list(evaluate(dt, baseline))
            assert len(rows) == 4900 and all(
                not row[9] or (row[10] and not row[11]) for row in rows
            )
            writer.writerows(rows)
            early = sum(row[8] for row in rows)
            split = sum(row[9] for row in rows)
            observed = sum(row[10] and not row[11] for row in rows)
            print(dt, early, split, observed, flush=True)
