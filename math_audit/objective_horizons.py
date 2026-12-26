"""Hold feasibility fixed and rank baseline spatial schedules by two burden horizons."""

import csv
from pathlib import Path

import numpy as np
from joint_control_timing import BASE_ECOLOGY, DEADLINE, SLOT, end_times, follow

ROOT = Path(__file__).resolve().parents[1]
H = 10
RULES = ("W", "T", "both", "full")


def evaluate(n, dt, candidates=None):
    advance, groups, burdens = end_times(n, dt, BASE_ECOLOGY, candidates)
    rows = []
    for slot, (pairs, states) in groups.items():
        offset = round((DEADLINE - slot * SLOT) / dt)
        horizon = round(H / dt)
        for start in range(0, len(pairs), 96):
            section = slice(start, start + 96)
            path = follow(states[section], advance, dt, offset + horizon, 0.0)
            good = (path[:, :, 0] >= 0.65) & (path[:, :, 1] <= 0.05)
            tail = np.trapezoid(path[:, offset:, 1], dx=dt, axis=1)
            for index, pair in enumerate(pairs[section]):
                w = good[index, : horizon + 1].all()
                t = good[index, offset:].all()
                j = burdens[pair]
                rows.append(
                    (
                        n,
                        dt,
                        *pair,
                        slot * SLOT,
                        j,
                        j + tail[index],
                        w,
                        t,
                        w and t,
                        good[index].all(),
                    )
                )
    return rows


def main():
    rows = evaluate(16, 0.125)
    assert len(rows) == 4900
    with (ROOT / "window_pairing.csv").open() as f:
        original = {
            (r["m"], r["b"]): (
                float(r["space_W_margin"]) >= 0,
                float(r["space_T_margin"]) >= 0,
            )
            for r in csv.DictReader(f)
        }
    assert all(original[tuple(row[2:4])] == tuple(row[7:9]) for row in rows)
    candidates = [tuple(row[2:4]) for row in rows if any(row[7:])]
    fine = evaluate(32, 0.0625, candidates)
    with (ROOT / "math_audit/objective_horizons.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ("grid", "dt", "m", "b", "W", "J50", "J60", *("pass_" + r for r in RULES))
        )
        writer.writerows(rows)
        writer.writerows(fine)
    with (ROOT / "math_audit/objective_rankings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "grid",
                "rule",
                "horizon",
                "eligible",
                "best_m",
                "best_b",
                "best_J",
                "second_m",
                "second_b",
                "second_J",
                "absolute_gap",
                "late_sync_J",
                "reduction_vs_late_sync",
            )
        )
        for data in (rows, fine):
            for i, rule in enumerate(RULES, 7):
                eligible = [row for row in data if row[i]]
                for j, horizon in ((5, 50), (6, 60)):
                    ranked = sorted(eligible, key=lambda row: (row[j], row[2:4]))
                    best, second = ranked[:2]
                    sync = next(
                        row[j] for row in ranked if row[2] == row[3] == "00001111"
                    )
                    writer.writerow(
                        (
                            best[0],
                            rule,
                            horizon,
                            len(eligible),
                            *best[2:4],
                            best[j],
                            *second[2:4],
                            second[j],
                            second[j] - best[j],
                            sync,
                            1 - best[j] / sync,
                        )
                    )
                    print(
                        best[0],
                        rule,
                        horizon,
                        len(ranked),
                        best[2:4],
                        best[j],
                        second[2:4],
                        second[j],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
