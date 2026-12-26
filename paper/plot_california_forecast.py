"""Compare treatment means and absolute prediction errors across all 51 plots."""
from figure_style import DATA, MM, BLUE, ORANGE, SLATE, TEAL, export, panel, plt
import numpy as np
import pandas as pd

plots = pd.read_csv(DATA/"annual_forecast_plots.csv")
summary = pd.read_csv(DATA/"annual_forecast_summary.csv").set_index("method")
assert plots.Plot.nunique() == len(plots) == 51
methods = [
    ("model", "Primary model", BLUE, "-"),
    ("wide", "Expanded search", ORANGE, (0,(4,1.7))),
    ("ratio_from08", "Retention factor", SLATE, (0,(1,1.4))),
    ("carry09", "2009 carry-forward", TEAL, (0,(5,1.4,1,1.4))),
]
fig,(means,errors) = plt.subplots(1,2,figsize=(162 / 25.4,87*MM))
fig.subplots_adjust(left=.06,right=.974,top=.747,bottom=.156,wspace=.38)
panel(means,"a","Mean cover by treatment",height=1.315,offset=-.115)
panel(errors,"b","Absolute error across plots",height=1.315,offset=-.115)
keys = ["observed"] + [item[0] for item in methods]
names = ["Observed"] + [item[1] for item in methods]
rows = np.arange(len(keys))
means.axhspan(-.64,.25,xmax=1.095,color="#EFF4F7",lw=0,clip_on=False)
for y, method, name in zip(rows, keys, names):
    row = summary.loc[method]
    assert np.isclose(row.NP-row.P,row.gap)
    for group in ["P","NP"]:
        assert np.isclose(plots.loc[plots.Trt == group,method].mean(),row[group])
    means.text(0, y-.33, name, va="center",fontsize=7,weight="bold" if y==0 else "normal")
    means.plot([row.P,row.NP],[y,y],lw=1.1,color="#97A9B0",zorder=2)
    means.text(1.08,y,f"{row.gap:.2f}",ha="right",va="center",fontsize=7,
               weight="bold" if y==0 else "normal",transform=means.get_yaxis_transform())
for column, marker, color, label in [("P","^",ORANGE,"Delayed"),("NP","o",BLUE,"Simultaneous")]:
    means.scatter(summary.loc[keys,column],rows,marker=marker,s=20,
                  color=color,lw=.5,edgecolors="white",label=label,zorder=3)
means.set(xlim=(0,70),ylim=(4.38,-.68),xticks=range(0,71,10),yticks=[],
          xlabel="Exotic annual grass cover (%)")
means.spines["left"].set_visible(False)
means.text(1.08,1.048,"Gap (pp)",transform=means.transAxes,ha="right",fontsize=6.8,weight="bold")
means.legend(loc="lower left",bbox_to_anchor=(-.045,1.105),ncol=2,handlelength=1,
             columnspacing=1.3)
for method, label, color, style in methods:
    residual = np.abs(plots[method].to_numpy()-plots.observed.to_numpy())
    assert np.isclose(residual.mean(),summary.at[method,"mae"])
    assert np.isfinite(residual).all() and residual.max() <= 70
    values, counts = np.unique(residual,return_counts=True)
    errors.step(np.r_[0,values,70],100*np.r_[0,counts.cumsum()/len(residual),1],
                where="post",lw=1.08,ls=style,color=color,label=label)
errors.set(xlim=(0,70),ylim=(0,104),xticks=range(0,71,10),yticks=[0,25,50,75,100],
           xlabel="Absolute error (percentage points)",ylabel="Plots within error threshold (%)")
errors.grid(axis="y")
errors.legend(loc="lower center",bbox_to_anchor=(.48,1.035),ncol=2,fontsize=6.6,
              handlelength=2.0,columnspacing=1,labelspacing=.6)
export(fig,"california_forecast",preview=True)
