"""Annual plot observations, treatment means and sensitivity to native species."""
from figure_style import DATA, MM, BLUE, ORANGE, SLATE, export, panel, plt
import numpy as np
import pandas as pd

annual = pd.read_csv(DATA/"california_intervals.csv").set_index("year")
omitted = pd.read_csv(DATA/"california_leave_species_out.csv").pivot(
    index="excluded_species", columns="year", values="difference_pp")
plots = pd.read_csv(DATA/"annual_forecast_plots.csv").set_index("Plot")
assert plots.index.is_unique and plots.Trt.value_counts().to_dict() == {"NP":32,"P":19}
# Each carry-forward predictor equals the original measurement from that year.
columns = ["carry08","carry09","observed"]
years = annual.index.to_numpy()
fig, (left,right) = plt.subplots(1,2,figsize=(162 / 25.4,80*MM))
fig.subplots_adjust(left=.098,right=.981,top=.788,bottom=.165,wspace=.54)
panel(left, "a", "Exotic annual grass cover", height=1.225, offset=-.20)
panel(right, "b", "Sensitivity to species composition", height=1.225, offset=-.20)
left.grid(axis="y")
for treatment, field, shift, color, marker, name in [
        ("NP","simultaneous_pct",-.113,BLUE,"o","Simultaneous"),
        ("P","delayed_exotic_pct",.113,ORANGE,"^","Delayed")]:
    values = plots.loc[plots.Trt == treatment, columns].to_numpy()
    assert np.allclose(values.mean(axis=0),annual[field])
    for j, year in enumerate(years):
        cover = values[:,j]
        # Symmetric horizontal stacking keeps identical observed values visible.
        for value, count in zip(*np.unique(cover, return_counts=True)):
            offsets = (np.arange(count)-(count-1)/2)*min(.048,.185/max(1,count-1))
            left.scatter(year+shift+offsets, np.full(count,value), marker=marker, s=6,
                         color=color, alpha=.42, edgecolors="none", zorder=2)
    left.plot(years+shift,annual[field],color=color,lw=1.15,marker=marker,ms=4.8,
              mec="white",mew=.6,label=f"{name} (n = {len(values)})",zorder=4)
left.set(xlim=(2007.61,2010.39),ylim=(-3,104),xticks=years,xticklabels=years.astype(str),
         yticks=[0,25,50,75,100],xlabel="Survey year",ylabel="Observed cover (%)")
left.legend(loc="lower center",bbox_to_anchor=(.5,1.025),ncol=2,handlelength=1.45,
            columnspacing=1,fontsize=6.8)

species = ["B","E","H","N"]
labels = ["All plots","B. carinatus","E. glaucus","H. brachyantherum","S. pulchra"]
rows = np.array([0,1.38,2.38,3.38,4.38])
right.axhspan(-.54,.54,color="#F1F5F7",lw=0,zorder=-1)
for year, offset, color, mark in [(2008,-.255,SLATE,"o"),(2009,0,BLUE,"s"),(2010,.255,ORANGE,"D")]:
    row = annual.loc[year]
    assert np.isclose(row.simultaneous_pct-row.delayed_exotic_pct,row.difference_pp)
    right.errorbar(row.difference_pp,offset,
                   xerr=[[row.difference_pp-row.lower_pp],[row.upper_pp-row.difference_pp]],
                   fmt="none",ecolor=color,elinewidth=.95,capsize=1.7,capthick=.7)
    right.scatter([row.difference_pp,*omitted.loc[species,year]],rows+offset,
                  s=16,marker=mark,color=color,edgecolor="white",lw=.45,zorder=3,label=str(year))
right.set(xlim=(0,40),ylim=(4.95,-.56),yticks=rows,yticklabels=labels,xticks=[0,10,20,30,40],
          xlabel="Cover difference (percentage points)")
right.tick_params(axis="y",length=0,pad=4)
right.spines["left"].set_visible(False)
right.get_yticklabels()[0].set_weight("bold")
for tick in right.get_yticklabels()[1:]:
    tick.set_fontstyle("italic")
right.grid(axis="x")
right.legend(loc="lower center",bbox_to_anchor=(.5,1.025),ncol=3,columnspacing=1.6,
             handlelength=1.0)
export(fig, "california_cover", preview=True)
