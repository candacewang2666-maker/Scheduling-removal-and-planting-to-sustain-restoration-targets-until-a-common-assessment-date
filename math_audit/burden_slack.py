"""Rank the 14 feasible spatial schedules by burden and minimum two-target slack."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from joint_control_timing import BASE_ECOLOGY, end_times, follow
from matplotlib import font_manager

HERE = Path(__file__).parent
ROOT = HERE.parent
DOC = ROOT / "应用论文LaTeX"


def pareto(rows):
    return {
        pair
        for pair, (j, s, *_) in rows.items()
        if not any(
            cost <= j and slack >= s and (cost < j or slack > s)
            for cost, slack, *_ in rows.values()
        )
    }


def draw(rows, front):
    font = DOC / "fonts/WetlandCJK-Regular.ttf"
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update(
        {
            "font.family": [
                font_manager.FontProperties(fname=font).get_name(),
                "DejaVu Sans",
            ],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(6.9, 3.1), layout="constrained")
    for pairs, color, marker, label in (
        (set(rows) - front, "#a5aaad", "o", "其余可行方案"),
        (front, "#15556d", "D", "非支配方案"),
    ):
        points = sorted((rows[p][0], 1000 * rows[p][1], p) for p in pairs)
        ax.scatter(
            [x for x, _, _ in points],
            [y for _, y, _ in points],
            s=30,
            marker=marker,
            color=color,
            label=label,
            zorder=3,
        )
        if pairs == front:
            for x, y, (_, bits) in points:
                ax.annotate(
                    bits,
                    (x, y),
                    xytext=(4, 5),
                    textcoords="offset points",
                    fontsize=8,
                    color=color,
                )
    ax.set(
        xlabel="项目期累计入侵负担",
        ylabel="统一窗口内最小余量（×0.001）",
        xlim=(11.4, 19.9),
        ylim=(-0.45, 9.7),
    )
    ax.grid(axis="y", lw=0.5, color="#dedede")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(DOC / "images/burden_slack.png", dpi=300)
    plt.close(fig)


def main():
    with (HERE / "objective_horizons.csv").open() as f:
        records = list(csv.DictReader(f))
    with (ROOT / "window_pairing.csv").open() as f:
        base = {(r["m"], r["b"]): float(r["space_T_margin"]) for r in csv.DictReader(f)}
    previous = None
    with (HERE / "burden_slack.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "n",
                "m",
                "b",
                "J50",
                "min_slack",
                "native_slack",
                "invader_slack",
                "pareto",
            )
        )
        for n, dt in ((16, 0.125), (32, 0.0625)):
            expected = {
                (r["m"], r["b"]): float(r["J50"])
                for r in records
                if r["grid"] == str(n) and r["pass_T"] == "True"
            }
            assert len(expected) == 14
            advance, stopped, costs = end_times(n, dt, BASE_ECOLOGY, list(expected))
            results = {}
            for slot, (pairs, states) in stopped.items():
                assert slot == 8
                path = follow(states, advance, dt, round(10 / dt), 0.0)
                for pair, trajectory in zip(pairs, path, strict=True):
                    native = trajectory[:, 0].min() - 0.65
                    invader = 0.05 - trajectory[:, 1].max()
                    slack = min(native, invader)
                    assert slack >= 0 and abs(costs[pair] - expected[pair]) < 1e-9
                    if n == 16:
                        assert abs(slack - base[pair]) < 1e-10
                    results[pair] = (costs[pair], slack, native, invader)
            frontier = pareto(results)
            for p in sorted(results, key=lambda p: results[p][0]):
                writer.writerow((n, *p, *results[p], p in frontier))
            if n == 16:
                draw(results, frontier)
            else:
                assert previous == frontier
            previous = frontier


if __name__ == "__main__":
    main()
