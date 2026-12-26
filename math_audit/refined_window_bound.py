"""Compare the withdrawal-state certificates with paired homogeneous trajectories."""

import csv
from pathlib import Path

import numpy as np
from joint_control_timing import (
    BASE_ECOLOGY,
    DEADLINE,
    SLOT,
    end_times,
    follow,
    well_mixed,
)

OUT = Path(__file__).parent
HORIZONS = (5, 10, 20)
U_MIN, V_MAX = 0.65, 0.05
BETA = 0.75
R = BETA * BASE_ECOLOGY.native_loss - BASE_ECOLOGY.invader_loss


def logistic_end(initial, capacity, rate, length):
    # Continuous extension of expm1(x)/x at zero, also valid for negative capacity.
    x = rate * length * capacity
    phi = np.divide(np.expm1(x), x, out=np.ones_like(initial), where=x != 0)
    return initial * np.exp(x) / (1 + initial * rate * length * phi)


def early_bounds(u, v, k, rate, horizon, pieces=4):
    upper = logistic_end(u, k, rate, horizon)
    original = v * np.maximum(1.0, np.exp(R * horizon) * (upper / u) ** BETA)
    lower_u = np.maximum(0.0, np.minimum(u, k - original))
    upper_u = u.copy()
    refined = v.copy()
    for j in range(pieces):
        start = j * horizon / pieces
        end = (j + 1) * horizon / pieces
        lower_v = v * np.exp(R * start) * (lower_u / u) ** BETA
        upper_u = logistic_end(upper_u, k - lower_v, rate, end - start)
        refined = np.maximum(refined, v * np.exp(R * end) * (upper_u / u) ** BETA)
    return original, refined


def evaluate(dt):
    advance, groups, _ = end_times(1, dt, BASE_ECOLOGY, geometry=well_mixed)
    rate = 2 * well_mixed(1)[3].item()
    k = 1 - BASE_ECOLOGY.native_loss / rate
    for slot, (pairs, states) in groups.items():
        w = slot * SLOT
        offset = round((DEADLINE - w) / dt)
        path = follow(states, advance, dt, offset + round(max(HORIZONS) / dt), 0.0)
        u, v = states[:, :, 0, 0].T
        budget = np.log(V_MAX / v) + BETA * np.log(u / U_MIN)
        good = (path[:, :, 0] >= U_MIN) & (path[:, :, 1] <= V_MAX)
        for h in HORIZONS:
            old, new = early_bounds(u, v, k, rate, h)
            single = early_bounds(u, v, k, rate, h, pieces=1)[1]
            assert np.all(new <= single + 1e-12) and np.all(single <= old + 1e-12)
            n = round(h / dt) + 1
            early = good[:, :n].all(axis=1)
            late = good[:, offset : offset + n].all(axis=1)
            v_peak = path[:, :n, 1].max(axis=1)
            assert np.all(v_peak <= new + 2e-7), (dt, h, float((v_peak - new).max()))
            excluded = (w == DEADLINE) | (u < U_MIN) | (v > V_MAX) | (budget < R * h)
            late_gap = R * (DEADLINE - w + h) - budget
            eligible = (u >= U_MIN) & (k - V_MAX >= U_MIN) & (late_gap > 0)
            old_flag = eligible & (old <= V_MAX)
            new_flag = eligible & (new <= V_MAX)
            assert np.all(~new_flag | (early & ~late)) and not np.any(
                new_flag & excluded
            )
            for i, (m, b) in enumerate(pairs):
                yield (
                    dt,
                    h,
                    m,
                    b,
                    w,
                    u[i],
                    v[i],
                    old[i],
                    new[i],
                    v_peak[i],
                    late_gap[i],
                    bool(early[i]),
                    bool(late[i]),
                    bool(old_flag[i]),
                    bool(new_flag[i]),
                    bool(excluded[i]),
                )


if __name__ == "__main__":
    with (OUT / "refined_window_bound.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "dt",
                "H",
                "m",
                "b",
                "W",
                "u_W",
                "v_W",
                "old_upper",
                "refined_upper",
                "step_v_peak",
                "late_gap",
                "pass_W",
                "pass_T",
                "old_split",
                "refined_split",
                "excluded",
            )
        )
        for dt in (0.125, 0.0625):
            rows = list(evaluate(dt))
            writer.writerows(rows)
            for h in HORIZONS:
                subset = [r for r in rows if r[1] == h and r[4] < DEADLINE]
                summary = [sum(r[11] and not r[12] for r in subset)] + [
                    sum(r[i] for r in subset) for i in (13, 14, 15)
                ]
                print("dt, H, observed split, old, refined, excluded:", dt, h, *summary)
