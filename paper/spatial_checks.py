"""Recompute the spatial sensitivity, envelope, worst-case and figure inputs.
Run in the manuscript directory with numpy. Does not require the parent project.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from itertools import product
from scheduling_extensions import codes,geom

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
OUT=DATA/'checks'
OUT.mkdir(parents=True,exist_ok=True)
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def rk(y,f,h):
    a=f(y)
    b=f(y+h*a/2)
    c=f(y+h*b/2)
    d=f(y+h*c)
    return y+h*(a+2*b+2*c+d)/6

def simulate(pairs,alpha=1.5,eta=.4,delta=.2,diff=.1,amp=.2,collateral=0.,trace=False):
    n=16
    dt=.125
    p0,init,D=geom(n,dt*diff/.1)
    p=p0.mean()+(amp/.2)*(p0-p0.mean())
    a=np.array([[list(m),list(b)] for m,b in pairs],int)
    W=np.max(a*np.arange(1,9),axis=(1,2))*50
    indicators=(a[:,0]+2*a[:,1]).T
    y=init[:,None]
    rows=[]
    stop=np.empty((2,len(pairs),n,n))
    ix=np.zeros(len(pairs),int)
    cost=np.zeros(1)
    lo=np.ones(len(pairs))
    hi=np.zeros(len(pairs))
    short=np.ones(len(pairs),bool)
    def reaction(Y):
        u,v=Y
        G=p*(1-u-v)
        return np.stack((u*(2*G-.5-collateral*M)+eta*B*G,v*(alpha*G-.3-delta*M)))
    if trace:
        history=np.empty((481,2,len(pairs)))
        history[0]=init.mean((1,2))[:,None]
    for slot in range(9):
        if slot<8:
            old=ix
            labels,ix=np.unique(4*old+indicators[slot],return_inverse=True)
            y=y[:,labels//4]
            cost=cost[labels//4]
        for l in range(0,len(cost),64):
            sl=slice(l,l+64)
            positions=np.flatnonzero((ix>=l)&(ix<l+64))
            sel=ix[positions]-l
            z=y[:,sl].copy()
            if slot<8:
                M=.8*(labels[sl]%2)[:,None,None]
                B=.8*((labels[sl]//2)%2)[:,None,None]
            else:M=B=0.
            prev=z[1].mean((1,2))
            for step in range(1,1+(50 if slot<8 else 80)):
                k=slot*50+step
                z=D@rk(D@z@D.T,reaction,dt)@D.T
                u,v=z.mean((2,3))
                if slot<8:cost[sl]+=dt*(prev+v)/2
                prev=v
                if trace:history[k][:,positions]=np.stack((u[sel],v[sel]))
                if k>=200:
                    if k%50==0 and k<=400:
                        hit=W[positions]==k
                        stop[:,positions[hit]]=z[:,sel[hit]]
                    idx=positions[W[positions]<=k]
                    if idx.size:
                        j=ix[idx]-l
                        lo[idx]=np.minimum(lo[idx],u[j])
                        hi[idx]=np.maximum(hi[idx],v[j])
                        short[idx]&=(k>W[idx]+80)|((u[j]>=.65)&(v[j]<=.05))
            y[:,sl]=z
    assert np.isfinite(stop).all() and np.all(stop>0)
    for i,(m,b) in enumerate(pairs):
        rows.append(dict(m=m,b=b,J=cost[ix[i]],min_u=lo[i],max_v=hi[i],short=short[i],
                         full=(lo[i]>=.65 and hi[i]<=.05),W=W[i]*dt))
    return rows,stop,p,(history if trace else None)

def profile(P):
    n=len(P)
    A=np.diff(np.eye(n),axis=0)*n
    L=-A.T@A
    H=.1*(np.kron(L,np.eye(n))+np.kron(np.eye(n),L))
    p=P.ravel()
    y=np.full_like(p,1-.25/p.mean())
    for _ in range(20):
        f=H@y+y*(2*p*(1-y)-.5)
        if abs(f).max()<1e-11:break
        y-=np.linalg.solve(H+np.diag(2*p*(1-2*y)-.5),f)
    assert abs(f).max()<1e-11 and min(y)>0
    return y.reshape(P.shape),abs(f).max()

def envelopes(scenario,rows,stop,P):
    phi,res=profile(P)
    q1,q2=(phi*P).min(),(phi*P).max()
    rho=(.2-.5*P*(1-phi)).max()
    assert rho>0
    def prof(Y):
        a,b=Y
        g=1-a-b
        return np.stack((2*a*np.minimum(q1*g,q2*g),b*(rho+1.5*np.maximum(q1*g,q2*g))))
    def crude(Y):
        a,b=Y
        g=1-a-b
        return np.stack((a*(2*np.minimum(P.min()*g,P.max()*g)-.5),b*(1.5*np.maximum(P.min()*g,P.max()*g)-.3)))
    out=[]
    for method,scale,fun in [('profile',phi,prof),('extrema',np.ones_like(phi),crude)]:
        u,v=stop/scale
        x=np.stack((u.min((1,2)),v.max((1,2))))
        dur=60-np.array([r['W'] for r in rows])
        for dt in [.025,.0125]:
            z=x.copy()
            minimum=z[0].copy()
            maximum=z[1].copy()
            for i in range(round(dur.max()/dt)):
                ids=np.flatnonzero(dur>i*dt)
                z[:,ids]=rk(z[:,ids],fun,dt)
                minimum[ids]=np.minimum(minimum[ids],z[0,ids])
                maximum[ids]=np.maximum(maximum[ids],z[1,ids])
            if method=='profile':
                assert np.max(abs(minimum-np.minimum(x[0],z[0])))<1e-11
                assert np.max(abs(maximum-np.maximum(x[1],z[1])))<1e-11
            su=minimum*scale.mean()-.65
            sv=.05-maximum*scale.mean()
            ok=(su>=0)&(sv>=0)
            assert all(r['full'] or not passed for r,passed in zip(rows,ok))
            print(scenario,method,dt,sum(ok),q1,q2,rho,res,flush=True)
            for i,r in enumerate(rows):
                if r['full'] or ok[i]:
                    out.append(dict(scenario=scenario,method=method,dt=dt,qmin=q1,qmax=q2,rho=rho,
                      residual=res,m=r['m'],b=r['b'],u_slack=su[i],v_slack=sv[i],passes=ok[i]))
    return out

def summary(name,rs):
    f=[s for s in rs if s['full']]
    w=min(f,key=lambda s:s['J']) if f else None
    result=dict(scenario=name,count=len(rs),full=len(f),short=sum(s['short'] for s in rs),J=w['J'] if w else '',
                removal=w['m'] if w else '',planting=w['b'] if w else '')
    print(result,flush=True)
    return result

def scan():
    opts=[('baseline',{}),('amplitude04',dict(amp=.4)),('uniform',dict(amp=0.))]
    for key,values in [('alpha',[1.35,1.65]),('eta',[.36,.44]),('delta',[.18,.22]),('diff',[.05,.2]),('collateral',[.002])]:
        opts.extend((key+str(a),{key:a}) for a in values)
    seq=codes(8)
    pairs=list(product(seq,seq))
    env=[];table=[]
    for name,args in opts:
        rows,stop,p,_=simulate(pairs,**args)
        table.append(summary(name,rows))
        write('sensitivity',table)
        if name in ('baseline','amplitude04','uniform'):
            env+=envelopes(name,rows,stop,p)
            write('envelopes',env)
        if name=='baseline':
            with (DATA/'assessment_windows.csv').open() as f:
                ref={(r['removal'],r['planting']):r for r in csv.DictReader(f) if r['n']=='16' and float(r['pulse'])==0 and float(r['loss'])==.3}
            assert len(ref)==len(rows)==4900
            for r in rows:
                t=ref[r['m'],r['b']]
                assert max(abs(float(t[x])-r[y]) for x,y in [('J','J'),('peak_v','max_v'),('min_u','min_u')])<1e-9
            write('baseline',rows)
            valid=[(r['m'],r['b']) for r in rows if r['full']]
            corners=[]
            for radius in [0,.0025,.005,.01,.02,.05]:
                rs,*_=simulate(valid,alpha=1.5*(1+radius),eta=.4*(1-radius),delta=.2*(1-radius))
                corners.append(summary(radius,rs))
            write('worst_case',corners)

if __name__=='__main__':scan()
