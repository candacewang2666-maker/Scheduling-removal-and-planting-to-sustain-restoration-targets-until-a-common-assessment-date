"""Show differences by completion date and the single project-window model reversal."""
import csv
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from joint_control_timing import BASE_ECOLOGY, end_times, well_mixed
from independent_verification import ROOT, model_geometry

MANUSCRIPT = ROOT / "应用论文LaTeX"
OUT = MANUSCRIPT / "images"
font = MANUSCRIPT / "fonts/WetlandCJK-Regular.ttf"
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({"font.family": [font_manager.FontProperties(fname=font).get_name(),"DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.unicode_minus":False})
blue, orange = "#195773","#ad5528"

def by_lead(rows):
    fig,(a,b) = plt.subplots(1,2,figsize=(7.2,2.85),layout="constrained")
    leads = sorted(set(float(r["lead"]) for r in rows))
    labels=[]
    for i,lead in enumerate(leads):
        group=[r for r in rows if float(r["lead"])==lead]
        labels.append(f"{lead:g}\n({len(group):,})")
        for col,color,marker,shift,label in (("space_W_margin",blue,"o",-0.09,"末次作业日"),
                                              ("space_T_margin",orange,"s",0.09,"统一验收日")):
            n=sum(float(r[col])>=0 for r in group)
            a.scatter(i+shift,100*n/len(group),s=24,color=color,marker=marker,label=label if i==0 else None)
        times=[float(r["space_first_v_above_after_W"]) for r in group if float(r["space_W_margin"])>=0 and float(r["space_T_margin"])<0]
        if times:
            assert np.isfinite(times).all()
            b.plot([i,i],[min(times),max(times)],color=blue,lw=2)
            b.scatter(i,np.median(times),s=28,color=blue)
            b.annotate(f"n={len(times)}",(i,np.median(times)),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
    a.set(xticks=range(len(leads)),xticklabels=labels,ylabel="窗口内达标的方案（%）",xlabel="提前完工时长（括号内为候选数）",ylim=(-5,110))
    a.legend(frameon=False,loc="center left",fontsize=8)
    b.set(xticks=range(1,len(leads)),xticklabels=[f"{x:g}" for x in leads[1:]],xlabel="提前完工时长",ylabel="首次检出超限距末次作业的时长",ylim=(8,30),xlim=(0.6,4.4))
    b.axhline(10,ls=":",color="0.55"); a.set_title("a   两种窗口的通过比例",loc="left");b.set_title("b   仅在较早窗口达标的方案",loc="left")
    fig.savefig(OUT/"completion_lead.png",dpi=300);plt.close(fig)

def trace(pair,spatial,size=16,dt=.125):
    advance,groups,_=end_times(size if spatial else 1,dt,BASE_ECOLOGY,[pair],**({} if spatial else {"geometry":well_mixed}))
    (_,state),=groups.values()
    habitat=model_geometry(size)[3] if spatial else well_mixed(1)[3]
    result=[]
    for i in range(round(10/dt)+1):
        u,v=state[0]
        g=habitat*(1-u-v)
        correction=1.5*((v*g).mean()/v.mean()-(u*g).mean()/u.mean())
        result.append((50+i*dt,u.mean(),v.mean(),np.log(v.mean())-.75*np.log(u.mean()),correction))
        if i<round(10/dt): state=advance(state,0.,0.,0.)
    return np.array(result)

def example(rows):
    flips=[r for r in rows if (float(r["space_T_margin"])>=0)!=(float(r["hom_T_margin"])>=0)]
    assert len(flips)==1 and float(flips[0]["lead"])==0
    pair=(flips[0]["m"],flips[0]["b"])
    sp,hm=trace(pair,True),trace(pair,False)
    integration=np.trapezoid(sp[:,4],sp[:,0])
    difference=sp[:,3]-hm[:,3]
    print("R differences, integral, numerical closure",difference[0],difference[-1],integration,difference[-1]-difference[0]-integration)
    fine=trace(pair,True,32,.0625)
    print("end v spatial / homogeneous / refined spatial",sp[-1,2],hm[-1,2],fine[-1,2])
    with (ROOT/"window_flip_trajectory.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("t","u_spatial","v_spatial","u_homogeneous","v_homogeneous","delta_log_ratio","covariance_rate"))
        w.writerows(zip(sp[:,0],sp[:,1],sp[:,2],hm[:,1],hm[:,2],difference,sp[:,4]))
    fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.6),layout="constrained")
    for path,color,style,label in ((hm,orange,"--","均质模型"),(sp,blue,"-","空间模型")):
        a.plot(path[:,0],path[:,2],style,color=color,label=label)
        b.plot(path[-3:,0],10000*(path[-3:,2]-.05),style,color=color,marker="o",ms=3,label=label)
    a.axhline(.05,color="0.5",ls=":");b.axhline(0,color="0.5",ls=":")
    a.set(xlabel="模型时间",ylabel="互花米草平均密度",title="a   统一验收窗口");a.legend(frameon=False)
    b.set(xlabel="模型时间",ylabel="超出上限的密度（单位 0.0001）",title="b   窗口末端",xticks=[59.75,59.875,60],xticklabels=["59.75","59.875","60"])
    fig.savefig(OUT/"window_model_flip.png",dpi=300);plt.close(fig)

if __name__=="__main__":
    with (ROOT/"window_pairing.csv").open() as handle: rows=list(csv.DictReader(handle))
    by_lead(rows);example(rows)
