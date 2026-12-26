"""Check finite-interval classification in the homogeneous equations.
The grid of cessation states is illustrative, not a sample from the scheduling problem.
"""
import numpy as np
from fractions import Fraction as F
from spatial_checks import write, rk
from math import factorial
def enclose(x):
    # Bounds on exp(x) for x >= 0, by summation and a geometric tail
    a=sum((x**i)/factorial(i) for i in range(51))
    assert 0<=x<52
    return a,a+x**51/factorial(51)/(1-x/52)
def rational():
    for s in (1,2,9):
        a,A=enclose(F(95*s,100))
        b,B=enclose(F(90*s,100))
        d=lambda x,y:1+F(65,95)*(x-1)+F(43,900)*(y-1)
        vl=F(43,1000)*b/d(A,B)
        vh=F(43,1000)*B/d(a,b)
        zl=(F(65,100)*a+F(43,1000)*b)/d(A,B)
        zh=(F(65,100)*A+F(43,1000)*B)/d(a,b)
        if s==1:assert zh<F(83,100) and vh<F(4909,100000)
        if s==2:assert vl>F(5069,100000)
        if s==9:assert zl>F(947,1000) and vh<F(3837,100000)
        print('exact rational bounds checked at',s)
def times(U,V,tu,tv,K,Kv,beta,r,L):
    assert r<0 and min(U.min(),V.min(),tu,tv)>0
    logC=np.log(V)-beta*np.log(U)
    su=np.clip((np.log(K-tu)-beta*np.log(tu)-logC)/r,0,L) if tu<K else np.full_like(U,L)
    sv=np.clip((np.log(tv)-beta*np.log(Kv-tv)-logC)/r,0,L) if tv<Kv else np.zeros_like(U)
    return su,sv
def analytic(s,u,v):
    a,b=np.exp(.95*s),np.exp(.90*s)
    d=1+u*(a-1)/.95+v*(b-1)/.9
    return u*a/d,v*b/d
def exact_grid():
    # Equal growth rates: independent extrema check from total density crossings.
    i,j=np.meshgrid(np.arange(1,100),np.arange(1,100))
    mask=i+j<=100
    U,V=i[mask]/100,j[mask]/100
    L=10.
    end=analytic(L,U,V)
    eU,eV=np.minimum(U,end[0]),np.maximum(V,end[1])
    low,high=eU.copy(),eV.copy()
    for level,native in ((.95,True),(.90,False)):
        a=np.zeros_like(U);b=a+L
        z0=U+V;z1=sum(end)
        ix=((z0>level)&(z1<level)) if native else ((z0<level)&(z1>level))
        for _ in range(55):
            mid=(a+b)/2
            z=sum(analytic(mid,U,V))
            left=(z>level) if native else (z<level)
            a,b=np.where(left,mid,a),np.where(left,b,mid)
        u,v=analytic((a+b)/2,U,V)
        if native:low[ix]=u[ix]
        else:high[ix]=v[ix]
    rows=[]
    for tu,tv in [(.65,.05),(.65,.25),(.88,.12),(.85,.22),(.925,.15),(.95,.9),(.1,.95)]:
        su,sv=times(U,V,tu,tv,.95,.9,1.,-.05,L)
        u=analytic(su,U,V)[0];v=analytic(sv,U,V)[1]
        ok=lambda x,y:(x>=tu-1e-12)&(y<=tv+1e-12)
        assert np.array_equal(u>=tu-1e-12,low>=tu-1e-12)
        assert np.array_equal(v<=tv+1e-12,high<=tv+1e-12)
        rows.append(dict(native=tu,invader=tv,count=len(U),two_endpoints=int(ok(eU,eV).sum()),
                extrema=int(ok(low,high).sum()),timed=int(ok(u,v).sum())))
    write('inspection_tests',rows)
    u,v=np.array([.65]),np.array([.043])
    su,sv=times(u,v,.65,.05,.95,.9,1.,-.05,10)
    print('example',su,sv,analytic(sv,u,v)[1]);print(rows)
def stress():
    rng=np.random.default_rng(228101)
    r=[]
    for beta,K,Kv in [(.75,.85,.76),(1.5,.8,.7),(.5,.8,-.1)]:
        states=rng.dirichlet(np.ones(3),size=1200)[:,:2].T
        U,V=states
        def f(y):
            u,v=y
            return np.stack([u*(K-u-v),beta*v*(Kv-u-v)])
        def at(s):
            y=states.copy()
            for _ in range(500):y=rk(y,f,s/500)
            return y
        y=states.copy()
        lo,hi=U.copy(),V.copy()
        for _ in range(2000):
            y=rk(y,f,.005)
            lo=np.minimum(lo,y[0]);hi=np.maximum(hi,y[1])
        for tu,tv in ((.1,.3),(.6,.15),(.78,.95),(.81,.1)):
            su,sv=times(U,V,tu,tv,K,Kv,beta,beta*(Kv-K),10)
            u,v=at(su)[0],at(sv)[1]
            assert np.array_equal(u>=tu,lo>=tu) and np.array_equal(v<=tv,hi<=tv)
            r.append(dict(beta=beta,K=K,Kv=Kv,tu=tu,tv=tv,n=len(U),mismatches=0))
    write('inspection_stress',r)
if __name__=='__main__':
    rational();exact_grid();stress()
