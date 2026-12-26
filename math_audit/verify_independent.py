"""Independently integrate the manuscript PDE after finite-volume discretization.

Uses a sparse flux matrix and an implicit adaptive solver, without importing
the manuscript's DCT, operator splitting, schedule enumeration or trapezoid objective.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csr_matrix, diags, eye, kron
from scipy.sparse.linalg import eigsh, spsolve

SCHEDULES = (
    ("early", "11110000", "11110000"),
    ("late", "00001111", "00001111"),
    ("dual", "00001111", "10011100"),
)
OUT = Path(__file__).parent / "independent_results.csv"


def grid(n):
    x = (np.arange(n) + .5) / n
    xx, yy = np.meshgrid(x, x)
    habitat = (.8 + .2*np.sin(np.pi*xx)*np.sin(np.pi*yy)).ravel()
    native = (.1 + .2*np.sin(np.pi*xx)*np.sin(np.pi*yy)).ravel()
    invader = (.2 + .1*np.sin(2*np.pi*xx)*np.sin(2*np.pi*yy)).ravel()
    main = np.full(n, -2.)
    main[[0, -1]] = -1
    lap = diags((np.ones(n-1), main, np.ones(n-1)), (-1, 0, 1), format="csr")*n**2
    diffusion = .1*(kron(eye(n), lap, format="csr") + kron(lap, eye(n), format="csr"))
    np.testing.assert_allclose(diffusion @ np.ones(n*n), 0, atol=1e-12, rtol=0)
    return habitat, np.r_[native, invader, 0.], diffusion


def run_schedule(n, mowing, planting, tolerance):
    p, state, diffusion = grid(n)
    cells = n*n
    ones = csr_matrix(np.full((1, cells), 1/cells))
    zero = csr_matrix((1, 1))
    stop = max(i+1 for i in range(8) if mowing[i] == "1" or planting[i] == "1")*6.25
    times, means = [], []
    for step in range(10):
        start, end = (step*6.25, (step+1)*6.25) if step < 8 else ((50, 60) if step == 8 else (60, 70))
        m = .8*int(mowing[step]) if step < 8 else 0.
        b = .8*int(planting[step]) if step < 8 else 0.
        loss = .3 + .2*m
        plant = .4*b

        def rhs(_, values):
            u, v = values[:cells], values[cells:-1]
            g = p*(1-u-v)
            return np.r_[diffusion @ u + u*(2*g-.5) + plant*g,
                         diffusion @ v + v*(1.5*g-loss),
                         v.mean() if step < 8 else 0]

        def jac(_, values):
            u, v = values[:cells], values[cells:-1]
            g = p*(1-u-v)
            u_competition = -(2*u+plant)*p
            v_competition = -1.5*v*p
            return bmat([
                [diffusion + diags(2*g-.5+u_competition), diags(u_competition), None],
                [diags(v_competition), diffusion + diags(1.5*g-loss+v_competition), None],
                [None, ones if step < 8 else 0*ones, zero],
            ], format="csc")

        # Every discontinuity is a segment boundary. Dense output is queried
        # every 0.0125 model time units for diagnostics.
        sample = np.linspace(start, end, round((end-start)*80)+1)
        result = solve_ivp(rhs, (start, end), state, method="BDF", jac=jac,
                           rtol=tolerance, atol=tolerance*.01, t_eval=sample)
        if not result.success:
            raise RuntimeError(result.message)
        state = result.y[:, -1]
        if step == 7:
            burden = float(state[-1])
        times.extend(result.t)
        means.extend(np.stack((result.y[:cells].mean(axis=0),
                               result.y[cells:-1].mean(axis=0)), axis=1))

    t = np.array(times)
    u, v = np.array(means).T
    passed = []
    envelopes = []
    for start in (50, stop):
        window = (t >= start) & (t <= start+10)
        passed.append(bool(np.all(u[window] >= .65) and np.all(v[window] <= .05)))
        gap = np.diff(t[window]).max()
        # Bounds between exact samples using -0.5*u <= u' and
        # -0.3*v <= v' <= 1.2*v on the mean densities after the last action.
        envelopes += [float(u[window].min()*np.exp(-.5*gap)),
                      float(v[window].max()*np.exp((1.2*.3/1.5)*gap))]
    failure = (t >= stop) & ((u < .65) | (v > .05))
    first_failure = float(t[failure].min()-stop) if np.any(failure) else ""
    return burden, *passed, float(u[t == 60][0]), float(v[t == 60][0]), first_failure, *envelopes


def check_spectral_bound():
    p, _, diff = grid(32)
    beta = .75
    for loss in (.45, .5, .55):
        u = np.full_like(p, .72)
        for _ in range(12):
            residual = diff @ u + u*(2*p*(1-u)-loss)
            derivative = diff + diags(2*p*(1-2*u)-loss)
            u -= spsolve(derivative.tocsc(), residual)
        assert np.linalg.norm(diff @ u + u*(2*p*(1-u)-loss), np.inf) < 1e-10
        potential = 1.5*p*(1-u)-.3
        rare = eigsh(diff + diags(potential), k=1, which="LA", tol=1e-11,
                     return_eigenvectors=False)[0]
        reference = beta*loss-.3
        assert potential.mean() <= rare < reference
        print(f"Eigenvalue check: loss={loss:.2f}, lower={potential.mean():.10f}, "
              f"growth={rare:.10f}, upper={reference:.10f}", flush=True)


def main():
    check_spectral_bound()
    with OUT.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("grid", "relative_tolerance", "schedule", "J", "T_pass", "W_pass",
                         "u_T_plus_10", "v_T_plus_10", "first_failure_after_W_sampled",
                         "T_native_lower_from_samples", "T_invader_upper_from_samples",
                         "W_native_lower_from_samples", "W_invader_upper_from_samples"))
        for n, tolerance in ((16, 1e-9), (32, 1e-9), (64, 1e-9)):
            for label, mowing, planting in SCHEDULES:
                record = run_schedule(n, mowing, planting, tolerance)
                assert record[1:3] == (label != "early", True)
                assert (record[6] >= .65 and record[7] <= .05) == record[1]
                assert (record[8] >= .65 and record[9] <= .05) == record[2]
                print(n, label, record, flush=True)
                writer.writerow((n, tolerance, label, *record))
                stream.flush()


if __name__ == "__main__":
    main()
