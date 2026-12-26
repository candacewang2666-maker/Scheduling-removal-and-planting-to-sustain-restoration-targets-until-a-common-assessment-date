"""Reproduce the diagnostic comparisons in Sections 4.2--4.4. No output files."""
import argparse
import os
from collections import Counter
from itertools import product
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from finite_checks import analytic, times
from scheduling_extensions import read, solve

DATA = Path(__file__).resolve().parent / "data"
BLOCKS = ["0" * i + "1111" + "0" * (4-i) for i in range(5)]
PAIRS = list(product(BLOCKS, repeat=2))


def homogeneous():
    p = .8813178663
    K, Kv = 1-.5/(2*p), 1-.425/(1.5*p)
    records = read(DATA / "invasion_regimes.csv")
    for dt in (.125, .0625):
        rows = [r for r in records if float(r["dt"]) == dt and float(r["lambda_v"]) == .425]
        u, v = np.array([(float(r["u_W"]), float(r["v_W"])) for r in rows]).T
        assert len(rows) == 4900 and (u >= .65).all() and (v <= .05).all()
        length = np.array([60.-float(r["W"]) for r in rows])
        su, sv = times(u, v, .65, .05, K, Kv, .75, -.05, length)
        assert not su.any() and not sv.any()
        print("Cessation", dt, K, Kv, "states passing", len(rows))

    for k in (100, 1000, 10000):
        i, j = np.meshgrid(np.arange(1 if k == 100 else 66, 100),
                           np.arange(1, 100 if k == 100 else k//20))
        total = i*(k//100) + j
        keep = total <= k
        u, v = i[keep]/100, j[keep]/k

        def passes(x, y):
            return (x >= .65-1e-12) & (y <= .05+1e-12)

        def window(a, b):
            x, y = analytic(a, u, v)
            X, Y = analytic(b, u, v)
            low, high = np.minimum(x, X), np.maximum(y, Y)
            for level, direction in ((.95, -1), (.9, 1)):
                cross = ((x+y-level)*direction < 0) & ((X+Y-level)*direction > 0)
                l, h = np.full(cross.sum(), float(a)), np.full(cross.sum(), float(b))
                x0, y0 = u[cross], v[cross]
                for _ in range(55):
                    mid = (l+h)/2
                    left = (sum(analytic(mid, x0, y0))-level)*direction < 0
                    l, h = np.where(left, mid, l), np.where(left, h, mid)
                m, n = analytic((l+h)/2, x0, y0)
                if direction == 1:
                    high[cross] = n
                else:
                    low[cross] = m
            return passes(low, high)

        endpoints = passes(u, v) & passes(*analytic(10., u, v))
        both, full = window(0, 1) & window(9, 10), window(0, 10)
        su, sv = times(u, v, .65, .05, .95, .90, 1., -.05, 10.)
        assert np.array_equal(full, passes(analytic(su, u, v)[0], analytic(sv, u, v)[1]))
        assert np.all(~full | both) and np.all(~both | endpoints)
        if k == 100:
            assert np.all(v[endpoints & ~full] == .05)
        for strict in ([False] if k == 100 else [False, True]):
            ix = total[keep] < k if strict else np.ones(u.shape, dtype=bool)
            print("Grid", k, "strict capacity", strict, "n / endpoints / both / full / missed",
                  *(int((ix & c).sum()) for c in (ix, endpoints, both, full, both & ~full)))
    u, v = np.array([.66]), np.array([.044])
    _, sv = times(u, v, .65, .05, .95, .90, 1., -.05, 10.)
    for t in (1., 2., sv[0], 9.):
        x, y = analytic(t, u, v)
        print("Strict example", t, "u, v, total", x[0], y[0], (x+y)[0])


def classify(rows, U, V):
    a = {k for k, r in rows.items() if float(r["min_u"]) >= U}
    b = {k for k, r in rows.items() if float(r["peak_v"]) <= V}
    return a, b, a & b


def best(rows, keys):
    return min(keys, key=lambda k: float(rows[k]["J"]), default=None)


def assess(rows, start, amplitude, targets, details=False):
    fixed, nonnested = {}, {}
    for W in sorted({float(r["W"]) for r in rows.values()}):
        group = {k for k, r in rows.items() if float(r["W"]) == W}
        terminal, full = [{k for k in group if float(rows[k][field]) >= 0}
                          for field in ("terminal_margin", "full_margin")]
        assert full <= terminal
        t, f = best(rows, terminal), best(rows, full)
        status = "neither" if not t else "terminal only" if not f else "same" if t == f else "switch"
        fixed[start, amplitude, W] = (status, terminal, full, t, f)
        if details and status == "switch":
            print("Within-date switch", start, amplitude, W, len(terminal), len(full))
            for key in (t, f):
                print(key, *(rows[key][j] for j in ("J", "min_u", "peak_v", "terminal_margin")))
    for U, V in targets:
        a, b, c = classify(rows, U, V)
        if a-b and b-a:
            winners = [best(rows, s) for s in (a, b, c)]
            nonnested[start, amplitude, U, V] = (a, b, c, winners)
            if details:
                print("Non-nested", start, amplitude, U, V, "counts", len(a), len(b), len(c))
                for key in winners:
                    print(key, *(rows[key][j] for j in ("W", "min_u", "peak_v", "J")))
    return fixed, nonnested


def fixed_date_profile(rows):
    """Independent cosine-matrix implementation for W=43.75 at the finest grid."""
    n, h = 64, .03125
    j = np.arange(n)
    x = (j + .5) / n
    q = np.sqrt(2/n) * np.cos(np.pi*j[:, None]*x)
    q[0]/=np.sqrt(2)
    heat=q.T@np.diag(np.exp(-.2*h*n*n*np.sin(np.pi*j/(2*n))**2))@q
    elev=np.outer(np.sin(np.pi*x),np.sin(np.pi*x))
    P=.8+.2*elev
    pairs=[p for p in product(range(4),repeat=2) if max(p)==3]
    wave = np.sin(2*np.pi*x)
    init = (.1 + .2*elev, .2 + .1*np.outer(wave, wave))
    u, v = [np.repeat(X[None], len(pairs), axis=0) for X in init]
    profile = {}
    J=np.zeros(len(pairs))
    maxv=np.zeros(len(pairs))
    for k in range(int(60/h)):
        t=k*h
        A,B=[((starts<=t)&(t<starts+25)).astype(float)[:,None,None] for starts in np.array(pairs).T*6.25]
        s=.15*(42<=t<44)
        def rhs(a,b):
            g=P*(1-a-b)
            return (2*a+.32*B)*g-.5*a, (1.5*g-.425-.16*A)*b+s*g
        vp=v.mean((1,2))
        x0,y0=heat@u@heat.T,heat@v@heat.T
        u1, v1 = rhs(x0, y0)
        u2, v2 = rhs(x0+.5*h*u1, y0+.5*h*v1)
        u3, v3 = rhs(x0+.5*h*u2, y0+.5*h*v2)
        u4, v4 = rhs(x0+h*u3, y0+h*v3)
        u = heat @ (x0+h*(u1+2*u2+2*u3+u4)/6) @ heat.T
        v = heat @ (y0+h*(v1+2*v2+2*v3+v4)/6) @ heat.T
        vm=v.mean((1,2))
        if t < 50:
            J += .5*h*(vp+vm)
        if t+h >= 43.75:
            maxv = np.maximum(maxv, vm)

        if t+h in (43.75, 44., 50.):
            profile[t+h] = vm.copy()
    for k, (a, b) in enumerate(pairs):
        r = rows[BLOCKS[a], BLOCKS[b]]
        assert abs(J[k]-r["J"]) < 1e-8 and abs(maxv[k]-r["peak_v"]) < 1e-8
    assert np.allclose(profile[44.], maxv, atol=1e-9, rtol=0.)
    print("Fixed W: columns are v(W), v(44), v(50), J")
    for k, (a,b) in enumerate(pairs):
        print(BLOCKS[a], BLOCKS[b], *(p[k] for p in profile.values()), J[k])
    print("Already above 0.05 at cessation:", int((profile[43.75] > .05).sum()))


def spatial(recompute):
    refs = read(DATA / "extensions/joint_targets.csv")
    targets = [(float(r["umin"]), float(r["vmax"])) for r in refs]
    assert len(set(targets)) == len(refs) == 100
    baseline = {(r["m"], r["b"]): {**r, "peak_v": r["max_v"]}
                for r in read(DATA / "checks/baseline.csv")}
    assert len(baseline) == 4900
    for pair, row in zip(targets, refs):
        a, b, c = classify(baseline, *pair)
        assert (a <= b or b <= a)
        assert (len(a), len(b), len(c)) == tuple(int(row[f]) for f in ("native", "invader", "joint"))
    print("All 100 baseline comparisons nested.")
    raw = read(DATA / "extensions/pulse_grid.csv")
    index = lambda seq: {(r["removal"], r["planting"]): r for r in seq}
    previous = None
    for n, dt in ((16, .125), (32, .0625)):
        fixed, nonnested = {}, {}
        for t, p in product((34, 38, 42, 46, 50), (.1, .125, .15)):
            archived = index(r for r in raw if int(r["n"]) == n and float(r["start"]) == t
                             and float(r["pulse"]) == p)
            assert set(archived) == set(PAIRS)
            rows = archived
            if recompute:
                rows = index(solve(PAIRS, n=n, dt=dt, loss=.425, start=t, pulse=p))
                assert max(abs(rows[k][field]-float(archived[k][field])) for k in rows
                           for field in ("W", "J", "min_u", "peak_v", "terminal_margin", "full_margin")) < 1e-8
            x, y = assess(rows, t, p, targets, details=n==32)
            fixed.update(x)
            nonnested.update(y)
        print("Grid", n, Counter(v[0] for v in fixed.values()), "non-nested", list(nonnested))
        assert previous is None or previous == (fixed, nonnested)
        previous = fixed, nonnested
    if recompute:
        for t in (42, 46):
            print("Refinement n=64, start", t)
            rows = index(solve(PAIRS, n=64, dt=.03125, loss=.425, start=t, pulse=.15))
            x, y = assess(rows, t, .15, targets, details=True)
            if t == 42:
                fixed_date_profile(rows)
            for data, ref in ((x, fixed), (y, nonnested)):
                assert data == {k: v for k, v in ref.items() if k[:2] == (t, .15)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="rerun pulse simulations and two refinements")
    homogeneous()
    spatial(parser.parse_args().recompute)
