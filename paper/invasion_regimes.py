"""Homogeneous invasion-rate comparison. Run from the scheduling project.
The parent directory supplies joint_control_timing and its solver dependencies.
"""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from joint_control_timing import BASE_ECOLOGY, SLOT, end_times, follow, well_mixed

P = well_mixed(1)[3].item()
K = 1 - .5/(2*P)
BETA = .75
EARLY = ("11110000", "11110000")


def run(loss, dt):
    ecology = replace(BASE_ECOLOGY, invader_loss=loss)
    advance, groups, costs = end_times(1, dt, ecology, geometry=well_mixed)
    r = .375-loss
    rows = []
    for slot, (pairs, states) in groups.items():
        w = slot*SLOT
        track = follow(states, advance, dt, round((60-w)/dt), 0.)
        s = np.arange(track.shape[1])*dt
        u, v = track.transpose(2, 0, 1)
        assert np.all((u>0)&(v>0)&(u+v<=1+1e-12))
        c = v[:,0]/u[:,0]**BETA
        error = np.abs(np.log(v)-BETA*np.log(u)-np.log(c[:,None])-r*s)
        ok = (u>=.65)&(v<=.05)
        if r<=0:
            uc = np.array([brentq(lambda x:x+ci*x**BETA-K,0,K) for ci in c])
            vc = K-uc
            certificate = ok[:,0] & (uc>=.65) & (vc<=.05)
            assert np.all(~certificate | ok.all(axis=1))
            assert np.all(u.min(axis=1)>=np.minimum(u[:,0],uc)-1e-8)
            assert np.all(v.max(axis=1)<=np.maximum(v[:,0],vc)+1e-8)
        for i, pair in enumerate(pairs):
            rows.append(dict(dt=dt,lambda_v=loss,r=round(r,6),removal=pair[0],planting=pair[1],
                             W=w,J=costs[pair],u_W=u[i,0],v_W=v[i,0],
                             short=ok[i,s<=10].all(),full=ok[i].all(),
                             indefinite_test=bool(certificate[i]) if r<=0 else None,
                             max_log_ratio_error=error[i].max()))
        if EARLY in pairs:
            i = pairs.index(EARLY)
            trace = pd.DataFrame(dict(lambda_v=loss,r=round(r,6),s=s,u=u[i],v=v[i]))
    df = pd.DataFrame(rows).sort_values(["removal","planting"]).reset_index(drop=True)
    assert len(df)==4900 and not df.duplicated(["removal","planting"]).any()
    return df, trace


def analyze():
    results, curves = [], []
    for loss in (.300,.375,.425):
        a, curve = run(loss,.125)
        b, _ = run(loss,.0625)
        for col in ["short","full","indefinite_test"]:
            assert a[col].equals(b[col])
        opt = a.loc[a.full].sort_values("J").iloc[0]
        fine = b.loc[b.full].sort_values("J").iloc[0]
        assert (opt.removal,opt.planting)==(fine.removal,fine.planting)
        print("CHECK",loss,a.short.sum(),a.full.sum(),a.indefinite_test.sum(),
              opt.removal,opt.planting,opt.J,a.max_log_ratio_error.max(),b.max_log_ratio_error.max())
        print(curve.iloc[[0,-1]])
        results.extend([a,b])
        curves.append(curve)
    pd.concat(results,ignore_index=True).to_csv(ROOT/"data/invasion_regimes.csv",index=False)
    traces = pd.concat(curves,ignore_index=True)
    traces.to_csv(ROOT/"data/invasion_regime_trajectories.csv",index=False)
    return traces


def plot(traces):
    from figure_style import INK, MM, ORANGE, SLATE, TEAL, export, panel, plt
    from matplotlib.ticker import NullLocator
    fig, (ratio, density) = plt.subplots(1, 2, figsize=(162*MM, 62*MM))
    fig.subplots_adjust(left=.088, right=.974, bottom=.192, top=.79, wspace=.39)
    panel(ratio, "a", "Change in the weighted log ratio", offset=-.19)
    panel(density, "b", "Invader density", offset=-.21)
    for ax in (ratio,density):
        ax.set(xlim=(0,35), xticks=np.arange(0,36,5), xlabel="Time since the last intervention")
    ratio.set(ylim=(-2,3),yticks=range(-2,4),ylabel=r"$\Delta\log(v/u^\beta)$")
    ratio.grid(axis="y")
    density.set_yscale("log")
    density.set(ylim=(.00004,.16), ylabel=r"Density, $v$", yticks=[.0001,.001,.01,.05,.1],
                yticklabels=["0.0001","0.001","0.01","0.05","0.1"])
    density.yaxis.set_minor_locator(NullLocator())
    density.axhline(.05,color=INK,linewidth=.65,ls=(0,(3,2)))
    density.text(1,.063,"Invader limit",fontsize=6.9)
    for r, color, ls, marker, label in [
            (.075, ORANGE, "-", "o", r"$r=0.075$"),
            (0., SLATE, (0,(5,2)), "s", r"$r=0$"),
            (-.05, TEAL, (0,(2,1.5)), "D", r"$r=-0.050$")]:
        d = traces[traces.r==r]
        value = np.log(d.v)-BETA*np.log(d.u)
        for ax, y in [(ratio,value-value.iloc[0]),(density,d.v)]:
            ax.plot(d.s,y,label=label,color=color,lw=1.25,ls=ls,
                    marker=marker,ms=3.3,markevery=[0,-1],clip_on=False,zorder=3)
    handles,labels = ratio.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.505,.988),ncol=3,
               columnspacing=2.2,handlelength=2.6,fontsize=7.4)
    export(fig,"invasion_regimes")


if __name__ == "__main__":
    plot(analyze())
