"""Extended scheduling experiments. Python 3.10+ and NumPy. Bit strings are chronological."""
import numpy as np
import csv,sys
from itertools import combinations,product
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'/'extensions'
OUT.mkdir(parents=True,exist_ok=True)
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def codes(n):
    return [''.join('1' if i in s else '0' for i in range(n)) for s in combinations(range(n),n//2)]
@lru_cache(None)
def geom(n,dt):
    x=(np.arange(n)+.5)/n
    g=np.outer(np.sin(np.pi*x),np.sin(np.pi*x))
    h=np.sin(2*np.pi*x)
    init=np.stack((.1+.2*g,.2+.1*np.outer(h,h)))
    L=n*np.diff(np.eye(n),axis=0)
    ev,V=np.linalg.eigh(-L.T@L)
    D=(V*np.exp(.1*dt*ev/2))@V.T
    assert np.max(abs(D.sum(0)-1))<1e-12
    return .8+.2*g,init,D
def solve(pairs,n=16,dt=.125,loss=.3,start=42.,pulse=0.,width=2.,anchor=None):
    """Strang split, discrete Neumann heat kernel, RK4 reactions, trapezoid cost."""
    P,init,D=geom(n,dt)
    a=np.array([[list(m),list(b)] for m,b in pairs],float)
    count,_,N=a.shape
    controls=.8*a.transpose(2,1,0)[:,:,:,None,None]
    steps=round(50/N/dt)
    W=np.max(np.arange(1,N+1)*a,axis=(1,2))*steps
    begin=W if anchor is None else np.full(count,round(anchor/dt))
    assert abs(steps*N*dt-50)<1e-10 and round(width/dt)*dt==width
    y=np.repeat(init[:,None],count,axis=1)
    def f(y):
        u,v=y
        G=P*(1-u-v)
        return np.stack(((2*u+.4*B)*G-.5*u, v*(1.5*G-loss-.2*M)+sig*G))
    j=np.zeros(count)
    lo=np.ones(count);hi=np.zeros(count);terminal=np.ones(count)
    for k in range(round(60/dt)):
        M,B=controls[k//steps] if k<steps*N else (0.,0.)
        sig=pulse if start<=k*dt<start+width else 0.
        prev=y[1].mean((1,2))
        z=D@y@D.T
        k1=f(z); k2=f(z+dt*k1/2); k3=f(z+dt*k2/2); k4=f(z+dt*k3)
        y=D@(z+dt*(k1+2*k2+2*k3+k4)/6)@D.T
        u,v=y.mean((2,3))
        if k<steps*N:j+=dt*(prev+v)/2
        np.minimum(lo,u,out=lo,where=k+1>=begin)
        np.maximum(hi,v,out=hi,where=k+1>=begin)
        if k+1>=steps*N:terminal=np.minimum(terminal,np.minimum(u-.65,.05-v))
    margin=np.minimum(lo-.65,.05-hi)
    assert np.isfinite(j+margin).all() and (margin<=terminal+1e-12).all()
    return [dict(n=n,dt=dt,loss=loss,start=start,pulse=pulse,width=width,removal=m,planting=b,
                 blocks=('0'+b).count('01'),overlap=sum(x==y=='1' for x,y in zip(m,b))*50/N,
                 W=W[i]*dt,J=j[i],min_u=lo[i],peak_v=hi[i],full_margin=margin[i],terminal_margin=terminal[i])
            for i,(m,b) in enumerate(pairs)]
def planting():
    C=codes(16)
    rows=[]
    for i in range(0,len(C),64):
        rows+=solve([('0000000011111111',b) for b in C[i:i+64]])
        if i%2048==0:print('computed',len(rows))
    assert len(rows)==12870
    save('planting16',rows)
    print('complete')

def best(rows,field='full_margin',eps=0):
    feasible=[s for s in rows if float(s[field])>=eps]
    return len(feasible), min(feasible,key=lambda s:float(s['J'])) if feasible else None
def pulse_grid():
    c=['0'*i+'1111'+'0'*(4-i) for i in range(5)]
    pairs=list(product(c,c))
    rows=[];summary=[]
    orig=[s for s in read(ROOT/'data/assessment_windows.csv') if s['n']=='16' and float(s['loss'])==.425 and float(s['pulse'])==.125]
    origin={(s['removal'],s['planting']):s for s in orig}
    for start,amp in product((34,38,42,46,50),(.10,.125,.15)):
        for n,dt in [(16,.125),(32,.0625)]:
            group=solve(pairs,n,dt,.425,start,amp)
            rows.extend(group)
            if start==42 and amp==.125 and n==16:
                for s in group:
                    r=origin[s['removal'],s['planting']]
                    for k in ('J','min_u','peak_v'):assert abs(s[k]-float(r[k]))<1e-9
            t,x=best(group,'terminal_margin');f,y=best(group)
            summary.append(dict(start=start,pulse=amp,n=n,dt=dt,terminal=t,full=f,
                changed=int(x!=y) if x and y else '',terminal_winner=x['removal']+'/'+x['planting'] if x else '',
                terminal_J=x['J'] if x else '',full_winner=y['removal']+'/'+y['planting'] if y else '',full_J=y['J'] if y else ''))
        delta=sum((s[k]>=0)!=(v[k]>=0) for s,v in zip(rows[-50:-25],rows[-25:]) for k in ('full_margin','terminal_margin'))
        print(start,amp,t,f,summary[-1]['changed'],'grid differences',delta)
    save('pulse_grid',rows);save('pulse_summary',summary)
def discrete():
    rows=read(OUT/'planting16.csv')
    eight=[r for r in read(ROOT/'data/assessment_windows.csv') if r['n']=='16' and float(r['loss'])==.3 and float(r['pulse'])==0]
    fixed=[r for r in eight if r['removal']=='00001111']
    nested={r['planting']:r for r in rows if r['planting'][::2]==r['planting'][1::2]}
    assert len(fixed)==len(nested)==70
    for r in fixed:
        q=nested[''.join(x+x for x in r['planting'])]
        assert max(abs(float(q[k])-float(r[k])) for k in ('J','peak_v','min_u'))<1e-9
        r['blocks']=('0'+r['planting']).count('01')
        r['full_margin']=min(float(r['min_u'])-.65,.05-float(r['peak_v']))
    ans=[];check=set()
    for N,d in [(8,fixed),(16,rows)]:
        for cap in (1,2,3,N//2):
            group=[r for r in d if int(r['blocks'])<=cap]
            for eps in (0,.001,.005):
                n,s=best(group,eps=eps)
                ans.append(dict(periods=N,block_cap=cap,eps=eps,candidates=len(group),passed=n,
                                planting=s['planting'],J=s['J'],margin=s['full_margin']))
                if N==16:check.add(s['planting'])
    save('planting_summary',ans)
    check.update(['1100001111110000','0000000011111111','0000111111000011'])
    for eps in (0,.001,.005):
        for side in (1,-1):
            subset=[r for r in rows if side*(float(r['full_margin'])-eps)>=0]
            check.add(min(subset,key=lambda s:abs(float(s['full_margin'])-eps))['planting'])
    q=[('0000000011111111',b) for b in sorted(check)]
    grids=[]
    for n,dt in [(16,.125),(32,.0625),(64,.03125)]:
        grids+=solve(q,n,dt)
    save('selected_refinements',grids)
    for eps in (0,.001,.005):
        print('grid',eps,[(best(grids[i:i+len(q)],eps=eps)[1]['planting']) for i in range(0,len(grids),len(q))])
    out=[]
    for u in [.64,.65,.66,.668,.669,.67,.675,.68,.69,.70]:
        for v in [.04,.045,.049,.0495,.05,.055,.06,.07,.08,.1]:
            un={i for i,r in enumerate(eight) if float(r['min_u'])>=u}
            vn={i for i,r in enumerate(eight) if float(r['peak_v'])<=v}
            pair=un & vn
            w=min([eight[i] for i in pair],key=lambda s:float(s['J']),default=None)
            out.append(dict(umin=u,vmax=v,native=len(un),invader=len(vn),joint=len(pair),removal=w['removal'] if w else '',planting=w['planting'] if w else '',J=w['J'] if w else ''))
    save('joint_targets',out)

def homogeneous():
    from math import exp
    cases=[]
    for s in (0,1,2,9,10):
        a,b=.65*exp(.95*s),.043*exp(.9*s)
        d=1+(a-.65)/.95+(b-.043)/.9
        cases.append(dict(s=s,u=a/d,v=b/d,total=(a+b)/d))
    assert cases[1]['v']<.05<cases[2]['v'] and cases[3]['v']<.05
    print(cases);save('transient_example',cases)
    states=read(ROOT/'data/invasion_regimes.csv')
    result=[];rows=[]
    p,y0,_=geom(16,.125);p=p.mean()
    u0,v0=y0.mean((1,2))
    for dt in [.125,.0625]:
        for loss in [.3,.375,.425]:
            d=[r for r in states if float(r['dt'])==dt and float(r['lambda_v'])==loss]
            assert len(d)==4900
            W=np.array([float(s['W']) for s in d])
            m=np.array([list(s['removal']) for s in d],float).T*.8
            b=np.array([list(s['planting']) for s in d],float).T*.8
            r=.375-loss
            y=np.zeros((3,len(d)));y[0]=u0;y[1]=v0
            stop=np.zeros_like(y)
            def fun(y):
                u,v,_=y
                G=p*(1-u-v)
                return np.stack((u*(2*G-.5)+.4*B*G,v*(1.5*G-loss-.2*M),B*G/u))
            lo=np.ones(len(d));hi=np.zeros(len(d))
            for k in range(round(60/dt)):
                j=int(k*dt//6.25)
                M,B=(m[j],b[j]) if j<8 else (0.,0.)
                k1=fun(y);k2=fun(y+dt*k1/2);k3=fun(y+dt*k2/2);k4=fun(y+dt*k3)
                y+=dt/6*(k1+2*k2+2*k3+k4)
                t=(k+1)*dt
                if t%6.25==0:stop[:,W==t]=y[:,W==t]
                np.minimum(lo,y[0],out=lo,where=t>=W)
                np.maximum(hi,y[1],out=hi,where=t>=W)
            assert max(np.max(abs(stop[i]-[float(s[k]) for s in d])) for i,k in enumerate(('u_W','v_W')))<1e-10
            full=np.minimum(lo-.65,.05-hi)
            edge=np.minimum(np.minimum(stop[0],y[0])-.65,.05-np.maximum(stop[1],y[1]))
            assert np.array_equal(full>=0,[s['full']=='True' for s in d])
            lhs=np.log(.05/stop[1])+.75*np.log(stop[0]/.65)-r*(60-W)
            rhs=np.log(.05/v0)+.75*np.log(u0/.65)-60*r+.2*20+.75*.4*stop[2]
            if loss<=.375:assert np.max(abs(edge-full))<1e-10
            rec=dict(dt=dt,loss=loss,pairs=len(d),endpoints=sum(edge>=0),full=sum(full>=0),misclassified=sum((edge>=0)!=(full>=0)),max_slack_error=np.max(abs(edge-full)),max_identity_error=max(abs(lhs-rhs)))
            print(rec);result.append(rec)
            if loss==.3:
                for i,s in enumerate(d):
                    rows.append(dict(dt=dt,removal=s['removal'],planting=s['planting'],W=W[i],integral=stop[2,i],lhs=lhs[i],rhs=rhs[i],full_margin=full[i],edge_margin=edge[i]))
    save('endpoint_summary',result);save('timing_identity',rows)

def audit_fine():
    results=[]
    allrows=read(OUT/'planting16.csv')
    for n,dt in [(16,.0625),(32,.125),(32,.0625)]:
        rows=[]
        for i in range(0,len(allrows),48):
            rows+=solve([(s['removal'],s['planting']) for s in allrows[i:i+48]],n,dt)
        for eps in (0,.001,.005):
            n0,s0=best(allrows,eps=eps)
            n1,s1=best(rows,eps=eps)
            flip=[s['planting'] for s,r in zip(rows,allrows) if (s['full_margin']>=eps)!=(float(r['full_margin'])>=eps)]
            results.append(dict(n=n,dt=dt,eps=eps,passed=n1,flips=len(flip),changed_codes='/'.join(flip),winner=s1['planting'],J=s1['J'],margin=s1['full_margin']))
            print(results[-1])
        save('refinement_summary',results)
def matched():
    data=read(OUT/'pulse_summary.csv')
    c=['0'*i+'1111'+'0'*(4-i) for i in range(5)]
    pairs=list(product(c,c))
    out=[]
    for r in data:
        if r['changed']!='1':continue
        group=solve(pairs,int(r['n']),float(r['dt']),.425,float(r['start']),float(r['pulse']),anchor=25.)
        x,y=[next(s for s in group if s['removal']+'/'+s['planting']==r[k]) for k in ('terminal_winner','full_winner')]
        assert x['W']==25 and y['W']>=float(r['start'])+2
        out.append(dict(n=r['n'],dt=r['dt'],start=r['start'],pulse=r['pulse'],W_terminal=x['W'],W_full=y['W'],
            terminal_peak_from25=x['peak_v'],full_peak_from25=y['peak_v'],full_min_native_from25=y['min_u'],passes_from25=best(group)[0]))
    save('common_start',out)

def verify():
    """Verify the decisions and counts quoted in the paper against the exported rows."""
    table=lambda name:read(OUT/(name+'.csv'))
    res=table('planting16')
    assert len(res)==len(set(s['planting'] for s in res))==12870
    assert all(s['removal']=='0000000011111111' and s['planting'].count('1')==8 for s in res)
    for eps,n,code in [(0,1605,'1000111111010000'),(.001,1104,'1001010111110000'),(.005,126,'1000001111111000')]:
        ok,w=best(res,eps=eps)
        assert ok==n and w['planting']==code
        selected=[r for r in table('selected_refinements') if r['planting']==code]
        assert len(selected)==3 and all(float(r['full_margin'])>=eps for r in selected)
    cells=table('joint_targets')
    assert len(cells)==100 and all(int(r['joint'])==min(int(r['native']),int(r['invader'])) for r in cells)
    pulse=table('pulse_summary')
    assert len(pulse)==30
    raw=table('pulse_grid')
    assert len(raw)==750
    signature=lambda s: (s['terminal'],s['full'],s['changed'],s['terminal_winner'],s['full_winner'])
    for i in range(0,750,50):
        for x,y in zip(raw[i:i+25],raw[i+25:i+50]):
            assert (x['removal'],x['planting'])==(y['removal'],y['planting'])
            assert all((float(x[k])>=0)==(float(y[k])>=0) for k in ('full_margin','terminal_margin'))
    assert all(signature(x)==signature(y) for x,y in zip(pulse[::2],pulse[1::2]))
    for n in ('16','32'):
        group=[s for s in pulse if s['n']==n]
        assert sum(s['changed']=='1' for s in group)==7
        assert sum(s['changed']=='0' for s in group)==6
        assert sum(s['full']==s['terminal']=='0' for s in group)==2
        common=[s for s in table('common_start') if s['n']==n]
        assert len(common)==7 and all(float(s['full_peak_from25'])<float(s['terminal_peak_from25']) for s in common)
        assert sum(float(s['full_peak_from25'])<=.05 and float(s['full_min_native_from25'])>=.65 for s in common)==4
    assert all(int(r['misclassified'])==0 for r in table('endpoint_summary'))
    print('Verified endpoint decisions, planting choices, dual thresholds, pulses and common-start checks.')

if __name__=='__main__':
    tasks={'homogeneous':homogeneous,'planting':planting,'discrete':discrete,'pulse':pulse_grid,
           'matched':matched,'fine':audit_fine,'verify':verify}
    args=sys.argv[1:]
    if not args or any(k not in tasks and k!='all' for k in args):
        raise SystemExit('Usage: python scheduling_extensions.py all | '+' '.join(tasks))
    for name,run in tasks.items():
        if name in args or 'all' in args:
            print('Running',name,flush=True)
            run()
