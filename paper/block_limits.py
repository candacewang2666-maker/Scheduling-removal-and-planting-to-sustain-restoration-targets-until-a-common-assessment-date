"""Reproduce the selected pulse comparisons with one to four runs per operation.
Uses the archived 25-pair results as checks. Output is under data/extensions.
"""
import os
from itertools import product
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

from scheduling_extensions import codes, solve, read, save

OUT = Path(__file__).resolve().parent / "data" / "extensions"


def key(r):
    return r["removal"], r["planting"]


def finish(pair):
    return 6.25 * (1 + max(x.rfind("1") for x in pair))


def blocks(pair):
    return max(("0" + x).count("01") for x in pair)


def passes(r, rule, u, v):
    if rule == "terminal":
        assert (u, v) == (.65, .05)
        return r["terminal_margin"] >= 0
    return ((rule == "invader" or r["min_u"] >= u) and
            (rule == "native" or r["peak_v"] <= v))


def evaluate(pairs, n, dt, start):
    rows = []
    for j in range(0, len(pairs), 32):
        rows.extend(solve(pairs[j:j+32], n=n, dt=dt, loss=.425,
                          start=start, pulse=.15, width=2.))
    assert set(map(key, rows)) == set(pairs)
    assert all(finish(key(r)) == r["W"] for r in rows)
    return rows


def main():
    schedules = list(product(codes(8), repeat=2))
    archive = read(OUT / "pulse_grid.csv")
    summary, coarse = [], {}
    for n, dt in [(16, .125), (32, .0625)]:
        for t in (42, 46):
            pairs = [p for p in schedules if t == 46 or finish(p) == 43.75]
            rows = evaluate(pairs, n, dt, t)
            print("Grid, pulse start, schedules", n, t, len(rows), flush=True)
            save(f"block_pulse_{t}_{n}", rows)
            ref = {key(r): r for r in archive if int(r["n"]) == n and float(r["start"]) == t
                   and float(r["pulse"]) == .15 and (t == 46 or float(r["W"]) == 43.75)}
            assert len(ref) == (7 if t == 42 else 25)
            for r in rows:
                if blocks(key(r)) == 1:
                    assert max(abs(r[k]-float(ref[key(r)][k])) for k in
                               ("J","min_u","peak_v","full_margin","terminal_margin")) < 1e-8
            thresholds = [(.65, .05)] if t == 42 else [(.675, .04), (.68, .04)]
            rules = ("terminal", "joint") if t == 42 else ("native", "invader", "joint")
            for cap in (1, 2, 3, 4):
                group = [r for r in rows if blocks(key(r)) <= cap]
                for u, v in thresholds:
                    for rule in rules:
                        ranked = sorted((r for r in group if passes(r, rule, u, v)),
                                        key=lambda r: r["J"])
                        winner = ranked[0]
                        result = set(map(key, ranked)), key(winner)
                        k = (t, cap, u, v, rule)
                        if n == 16:
                            coarse[k] = result
                        else:
                            assert result == coarse[k], k
                        gap = ranked[1]["J"]-winner["J"] if len(ranked)>1 else ""
                        assert gap == "" or gap > 1e-8
                        summary.append(dict(n=n, dt=dt, start=t, cap=cap, U=u, V=v,
                            rule=rule, candidates=len(group), passed=len(ranked),
                            removal=winner["removal"], planting=winner["planting"],
                            W=winner["W"], J=winner["J"], min_u=winner["min_u"],
                            peak_v=winner["peak_v"], runner_gap=gap))
    save("block_limits", summary)
    print("All feasible sets and minimizing sequences agree across resolutions.")


if __name__ == "__main__":
    main()
