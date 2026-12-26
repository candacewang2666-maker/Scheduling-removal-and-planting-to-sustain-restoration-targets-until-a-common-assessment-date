"""Plot allowable post-withdrawal pressure and its optimized treatment burden."""

import csv

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from joint_control import ACTIVE, BASE_ECOLOGY, CHECKPOINTS, ROOT, SLOT
from joint_control_decision import EARLY_SYNC, LATE_SYNC
from joint_control_frontier import INVADER_MAX, NATIVE_MIN
from joint_control_timing import DEADLINE, end_times, follow


def plot_followup():
    dt = .0625
    with (ROOT / "joint_control_decision_summary.csv").open() as stream:
        joint = next(row for row in csv.DictReader(stream)
                     if row["exposure"] == "none" and row["requirement"] == "both")
    policies = {
        EARLY_SYNC: ("E  Early synchronized", "#ad4725", "--"),
        LATE_SYNC: ("L  Late synchronized", "#654995", "-."),
        (joint["mowing"], joint["planting"]): ("O  Optimized for both windows", "#126b62", "-"),
    }
    advance, stopped, _ = end_times(32, dt, BASE_ECOLOGY, policies)
    length = max(CHECKPOINTS)
    final_time = DEADLINE + length
    early_stop = min(stopped) * SLOT
    fig = plt.figure(figsize=(10, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.02, 1.45))
    calendar = fig.add_subplot(grid[0, :])
    axes = (fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]))
    titles = ("b  Native vegetation", "c  Invasive cordgrass")
    action_colors = ("#3a5d75", "#73a34f")
    for j, pair in enumerate(policies):
        for action, (word, color) in enumerate(zip(pair, action_colors, strict=True)):
            for i, active in enumerate(word):
                if active == "1":
                    calendar.barh(2 * j + action, SLOT * .94, left=i * SLOT,
                                  height=.69, color=color)
        stop = (max(word.rfind("1") for word in pair) + 1) * SLOT
        calendar.scatter(stop, 2 * j + .5, marker="D", s=17, color="#16252a", zorder=4)
    calendar.axvline(DEADLINE, color="#596574", lw=1, ls=":")
    calendar.set(title="a  Equal-effort schedules", xlabel="Project time (model units)",
                 xlim=(-.2, final_time + .5), ylim=(5.7, -.7),
                 xticks=np.arange(9) * SLOT,
                 xticklabels=[f"{time:g}" for time in np.arange(9) * SLOT],
                 yticks=range(6), yticklabels=[f"{code}  {action}" for code in ("E", "L", "O")
                                              for action in ("clear", "plant")])
    calendar.grid(axis="x", alpha=.25)
    calendar.spines[["top", "right", "left"]].set_visible(False)
    calendar.tick_params(axis="y", length=0)
    calendar.legend(handles=[Patch(color=c, label=l) for c, l in zip(action_colors, ("Clear", "Plant"), strict=True)],
                    loc="upper right", frameon=False, fontsize=8)
    calendar.text(.99, .06, "◆  Last action  W\n···  Project date  T", transform=calendar.transAxes,
                  ha="right", va="bottom", fontsize=8, color="#46535b")
    for species, (axis, title, threshold) in enumerate(zip(axes, titles, (NATIVE_MIN, INVADER_MAX), strict=True)):
        axis.axvspan(early_stop, early_stop + length, color="#ad4725", alpha=.10)
        axis.axvspan(DEADLINE, final_time, color="#617187", alpha=.12)
        axis.axhline(threshold, color="#505660", linewidth=1, linestyle=":")
        axis.set(title=title, xlabel="Project time (model units)", ylabel="Mean density",
                 xlim=(early_stop - 1, final_time + 1), xticks=(25, 35, 45, 50, 60))
        axis.spines[["top", "right"]].set_visible(False)
    for slot, (pairs, state) in stopped.items():
        origin = slot * SLOT
        steps = round((final_time - origin) / dt)
        values = follow(state, advance, dt, steps, 0.)
        times = origin + np.arange(steps + 1) * dt
        checkpoints = sorted({round((start + h - origin) / dt) for start in (origin, DEADLINE)
                              for h in CHECKPOINTS})
        for i, policy in enumerate(pairs):
            label, color, style = policies[policy]
            for species, axis in enumerate(axes):
                axis.plot(times, values[i, :, species], color=color, linestyle=style, linewidth=2, label=label)
                axis.scatter(times[checkpoints], values[i, checkpoints, species], color=color, s=13, zorder=3)
    axes[1].legend(loc="upper left", frameon=False, fontsize=7.8)
    fig.savefig(ROOT/"应用论文LaTeX"/"images"/"joint_control_followup.png", dpi=300)
    plt.close(fig)


def main():
    with (ROOT/"joint_control_frontier.csv").open() as file:
        rows = list(csv.DictReader(file))
    scale = 1000
    xmax = scale*max(float(r["input_right"]) for r in rows)*1.14
    colors = {2: "#167260", 3: "#275ca6", 4: "#702d52"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 3.8), layout="constrained",
                                      gridspec_kw={"width_ratios": (1, 1.25)})
    for k in range(ACTIVE+1):
        by_cap = [r for r in rows if int(r["parallel_cap"]) == k]
        left.barh(k, xmax, color="#e9edf2", height=.68)
        if not by_cap:
            left.text(.09, k, "No feasible schedule", va="center", color="#354259", fontsize=8)
            continue
        limit = scale*float(by_cap[-1]["input_right"])
        left.barh(k, limit, color=colors[k], height=.68)
        left.text(limit+.04, k, f"{limit:.3f}", va="center", fontsize=8)

    styles = {2: "--", 3: "-.", 4: "-"}
    for k in reversed(range(ACTIVE+1)):
        by_cap = [r for r in rows if int(r["parallel_cap"]) == k]
        if not by_cap:
            continue
        edges = np.r_[0., [float(r["input_right"]) for r in by_cap]]*scale
        cost = [float(r["minimum_burden"]) for r in by_cap]
        right.stairs(cost, edges, baseline=None, color=colors[k], linestyle=styles[k],
                     linewidth=2, label=f"At most {k} parallel slots")
        right.scatter(edges[-1], cost[-1], color=colors[k], s=23, zorder=3)

    left.set_title("a  Feasible pressure by parallel capacity", loc="left", fontsize=11)
    right.set_title("b  Lowest burden at each feasible pressure", loc="left", fontsize=11)
    left.set(yticks=range(ACTIVE+1), ylabel="Maximum parallel slots", xlim=(0, xmax))
    right.set(xlim=(0, xmax), ylim=(11.4, 19.1), ylabel="Cumulative invasion burden")
    for axis in (left, right):
        axis.set_xlabel("External input after withdrawal, σ (×10⁻³)")
        axis.spines[["top", "right"]].set_visible(False)
    right.grid(axis="y", color="#e9edf2", zorder=0)
    right.legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(ROOT/"joint_control_pressure.png", dpi=250)
    plot_followup()


if __name__ == "__main__":
    main()
