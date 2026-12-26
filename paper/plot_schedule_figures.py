"""Treatment intervals, post-treatment densities and the burden--margin trade-off."""
from figure_style import DATA, INK, MM, ORANGE, SLATE, TEAL, export, panel, plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

schemes = [
    ("E", "11110000", "11110000", ORANGE, "o"),
    ("L", "00001111", "00001111", SLATE, "s"),
    ("O", "00001111", "10011100", TEAL, "D"),
]
period = 6.25
short = 10
end = 60
fig = plt.figure(figsize=(162 / 25.4, 109*MM))
grid = fig.add_gridspec(2, 2, left=.11, right=.976, top=.902, bottom=.116,
                        hspace=.65, wspace=.32, height_ratios=[.86, 1.14])
timeline = fig.add_subplot(grid[0, :])
native = fig.add_subplot(grid[1, 0])
invader = fig.add_subplot(grid[1, 1])
panel(timeline, "a", "Treatment schedule", offset=-.069, height=1.15)
panel(native, "b", "Native vegetation", height=1.09)
panel(invader, "c", "Smooth cordgrass", height=1.09)

follow, extension = "#BCCCD7", "#E6EDF1"
timeline.legend(handles=[Patch(color=follow, label="First 10 units after treatment"),
                         Patch(color=extension, label="Additional follow-up")],
                loc="center right", bbox_to_anchor=(1,1.18), ncol=2,
                handlelength=1.25, columnspacing=1.5)
timeline.set(xlim=(0,60), ylim=(-.55,6.95), yticks=[],
             xticks=[0, 12.5, 25, 35, 50, 60],
             xticklabels=["0","12.5","25","35","50","60"], xlabel="Model time")
timeline.spines["left"].set_visible(False)
for i, (name, removal, planting, color, marker) in enumerate(schemes):
    stop = period * (1 + max(j for j in range(8) if "1" in (removal[j], planting[j])))
    center = 5.95 - i*2.7
    timeline.text(-6.4, center, name, color=color, ha="center", va="center",
                  fontsize=8, weight="bold", clip_on=False)
    for y, code, activity in [(center+.45, removal, "Removal"), (center-.45, planting, "Planting")]:
        timeline.text(-.7, y, activity, va="center", ha="right", fontsize=6.8)
        for j, active in enumerate(code):
            if j*period < stop:
                timeline.barh(y, period, left=j*period, height=.78,
                              color=color if active=="1" else "#F5F6F7", ec="white", lw=.62)
        timeline.barh(y, short, left=stop, height=.78, color=follow, ec="white", lw=.62)
        if stop+short < end:
            timeline.barh(y, end-stop-short, left=stop+short, height=.78,
                          color=extension, ec="white", lw=.62)
    with np.load(DATA / f"trajectory_{name}_n16.npz") as trace:
        times = trace["time"]
        sel = times >= stop
        assert times[sel][0] == stop and times[-1] == end
        for ax, key in [(native, "u"), (invader, "v")]:
            ax.plot(times[sel], trace[key][sel], lw=1.25, color=color,
                    marker=marker, markevery=[0,-1], ms=3.6, mew=.45, mec="white",
                    clip_on=False, zorder=4)
timeline.axvline(50, color=SLATE, ls=(0,(2,2)), lw=.65)
for ax, threshold, lim, ticks, bad in [
        (native, .65, (.61,.77), [.62,.65,.68,.71,.74,.77], (.61,.65)),
        (invader, .05, (0,.10), [0,.025,.05,.075,.10], (.05,.10))]:
    ax.axhspan(*bad, color="#F4F6F7", lw=0)
    ax.axhline(threshold, color=INK, ls=(0,(3,2)), lw=.7)
    ax.axvline(50, color="#8A9BA4", ls=(0,(2,2)), lw=.6)
    ax.set(xlim=(25,60), ylim=lim, xticks=[25,35,45,50,60], yticks=ticks,
           xlabel="Model time", ylabel="Mean density")
    for label, value in zip(ax.get_yticklabels(), ticks):
        if value == threshold:
            label.set_weight("bold")
for ax, coordinates in [(native, [(34,.716),(52,.742),(54,.6745)]),
                         (invader, [(41,.037),(56,.021),(52.5,.036)])]:
    for (name, _, _, color, _), (x,y) in zip(schemes, coordinates):
        ax.text(x, y, name, color=color, weight="bold", ha="center", va="center")
export(fig, "sustained_trajectories")

schedules = pd.read_csv(DATA/"feasible_baseline.csv", dtype={"m":str,"b":str})
assert len(schedules) == 14 and schedules.pareto.sum() == 6
assert np.allclose(schedules.min_slack, np.minimum(schedules.native_slack, schedules.invader_slack))
fig, ax = plt.subplots(figsize=(145.8 / 25.4, 74*MM))
fig.subplots_adjust(left=.13, right=.978, bottom=.185, top=.845)
for nondominated, symbol, color, label in [
        (False, "o", "#8C9DA9", "Other feasible schedules"),
        (True, "D", TEAL, "Nondominated schedules")]:
    group = schedules.loc[schedules.pareto == nondominated]
    ax.scatter(group.J50, group.min_slack, marker=symbol, color=color,
               s=22 if nondominated else 18, edgecolor="white", lw=.55, zorder=4, label=label)
ax.axhline(.005, color=ORANGE, ls=(0,(4,2)), lw=.85)
ax.text(11.95, .00534, "Required margin = 0.005", color=ORANGE, fontsize=7.2)
ax.set(xlim=(11.75,18.8), ylim=(-.00048,.009), xticks=range(12,19),
       yticks=[0,.002,.004,.006,.008], ylabel="Minimum density margin",
       xlabel="Cumulative invasion burden during the project, J")
ax.grid(axis="y")
ax.legend(loc="lower left", bbox_to_anchor=(-.025,1.025), ncol=2, columnspacing=2)
for code, label, xytext, ha in [
        ("10011100","O  Lowest burden",(0,8),"left"),
        ("00011110","R  Lowest burden with required margin",(-7,0),"right"),
        ("00001111","L  Synchronous",(0,-13),"right")]:
    row = schedules.loc[schedules.b == code].iloc[0]
    ax.annotate(label,(row.J50,row.min_slack),xytext=xytext,textcoords="offset points",
                ha=ha, va="center", fontsize=7.2, weight="bold")
export(fig, "sustained_slack")
