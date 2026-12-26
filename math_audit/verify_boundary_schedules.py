"""Independent unsplit BDF check of both windows for every baseline model reversal."""

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csr_matrix, diags
from verify_independent import grid

ROOT = Path(__file__).resolve().parents[1]
T, H, SLOT = 50.0, 10.0, 6.25


def integrate(m, b, n, geometry):
    if geometry == "spatial":
        p, initial, lap = grid(n)
        y = initial[:-1]
    else:
        if geometry == "mean16":
            p16, initial, _ = grid(16)
            p = np.array([p16.mean()])
            y = np.array([initial[:256].mean(), initial[256:-1].mean()])
        else:
            p = np.array([0.8 + 0.8 / np.pi**2])
            y = np.array([0.1 + 0.8 / np.pi**2, 0.2])
        lap = csr_matrix((1, 1))
    cells = p.size
    stop = SLOT * (max(m.rfind("1"), b.rfind("1")) + 1)
    windows = {"W": stop, "T": T}
    minima = {key: (np.inf, "", np.nan) for key in windows}
    for j in range(9):
        start = j * SLOT
        end = start + SLOT if j < 8 else T + H
        plant = 0.32 * int(b[j]) if j < 8 else 0.0
        loss = 0.3 + (0.16 * int(m[j]) if j < 8 else 0.0)

        def rhs(t, state, plant, loss):
            u, v = state[:cells], state[cells:]
            g = p * (1 - u - v)
            return np.r_[
                lap @ u + (2 * u + plant) * g - 0.5 * u, lap @ v + v * (1.5 * g - loss)
            ]

        def jac(t, state, plant, loss):
            u, v = state[:cells], state[cells:]
            g = p * (1 - u - v)
            cross_u, cross_v = -(2 * u + plant) * p, -1.5 * v * p
            return bmat(
                [
                    [lap + diags(2 * g - 0.5 + cross_u), diags(cross_u)],
                    [diags(cross_v), lap + diags(1.5 * g - loss + cross_v)],
                ],
                format="csc",
            )

        times = np.linspace(start, end, round((end - start) * 80) + 1)
        sol = solve_ivp(
            rhs,
            (start, end),
            y,
            t_eval=times,
            args=(plant, loss),
            jac=jac,
            method="BDF",
            rtol=1e-9,
            atol=1e-11,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:, -1].copy()
        u, v = sol.y[:cells].mean(axis=0), sol.y[cells:].mean(axis=0)
        for key, q in windows.items():
            mask = (times >= q) & (times <= q + H)
            if mask.any():
                for name, margin in (("u", u - 0.65), ("v", 0.05 - v)):
                    index = np.flatnonzero(mask)[np.argmin(margin[mask])]
                    if margin[index] < minima[key][0]:
                        minima[key] = (margin[index], name, times[index])
    return minima


def main():
    with (ROOT / "window_pairing.csv").open() as f:
        cases = [
            r
            for r in csv.DictReader(f)
            if any(
                (float(r[f"space_{k}_margin"]) >= 0)
                != (float(r[f"hom_{k}_margin"]) >= 0)
                for k in ("W", "T")
            )
        ]
    assert len(cases) == 7
    with (ROOT / "math_audit/boundary_bdf.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "m",
                "b",
                "geometry",
                "grid",
                "window",
                "minimum_margin",
                "limiting_species",
                "time",
                "dt_output",
                "rtol",
            )
        )
        for case in cases:
            for geom, n in (
                ("mean16", 1),
                ("continuum_mean", 1),
                ("spatial", 32),
                ("spatial", 64),
            ):
                for k, result in integrate(case["m"], case["b"], n, geom).items():
                    w.writerow(
                        (case["m"], case["b"], geom, n, k, *result, 0.0125, 1e-9)
                    )
                f.flush()
            print(case["m"], case["b"], flush=True)


if __name__ == "__main__":
    main()
