"""Section 4.2. Generate cessation states from actual eight-period controls.
Search for examples, not frequencies. Uses the equal-growth explicit solution
after cessation and integrates the controlled system by classical RK4.
"""
from itertools import product
import numpy as np
from finite_checks import analytic, times
from scheduling_extensions import codes, save, read, ROOT

U, V = .65, .05
K, KV = .95, .90
DT = (.125, .0625)
PARAMS = (.116, .016)
PAIRS = list(product(codes(8), repeat=2))
CONTROLS = .8*np.array([[list(m), list(b)] for m,b in PAIRS], float).transpose(2,1,0)
FINISH = 6.25*np.array([1+max(m.rfind('1'), b.rfind('1')) for m,b in PAIRS])


def state(u, v, s):
    # Both intrinsic coefficients and both losses are 1/10 of Counterexample 1.
    return analytic(.1*s, u, v)


def integrate_period(u, v, M, B, delta, eta, dt):
    def rhs(x, y):
        vacancy = 1-x-y
        return (.1*x + eta*B)*vacancy - .005*x, y*(.1*vacancy-.01-delta*M)
    amount = np.zeros_like(v)
    for _ in range(round(6.25/dt)):
        f1,g1 = rhs(u, v)
        f2,g2 = rhs(u+dt*f1/2, v+dt*g1/2)
        f3,g3 = rhs(u+dt*f2/2, v+dt*g2/2)
        f4,g4 = rhs(u+dt*f3, v+dt*g3)
        old = v
        u = u + dt*(f1+2*f2+2*f3+f4)/6
        v = v + dt*(g1+2*g2+2*g3+g4)/6
        amount += dt*(old+v)/2
        assert np.all((u>0)&(v>0)&(u+v<=1))
    return u, v, amount


def span(u, v, start, end):
    """Extrema on a closed interval from the one-way level crossings."""
    x, y = state(u, v, start)
    X, Y = state(u, v, end)
    low, high = np.minimum(x, X), np.maximum(y, Y)
    for level, direction in ((K, -1), (KV, 1)):
        l = np.full_like(u, start)
        r = np.full_like(u, end)
        crosses = (direction*(x+y-level)<0) & (direction*(X+Y-level)>0)
        for _ in range(52):
            mid = .5*(l+r)
            left = (sum(state(u, v, mid))-level)*direction < 0
            l, r = np.where(left, mid, l), np.where(left, r, mid)
        point = .5*(l+r)
        a, b = state(u, v, point)
        if direction < 0:
            low[crosses] = a[crosses]
        else:
            high[crosses] = b[crosses]
            peak_time = np.where(crosses, point, np.where(y>=Y, start, end))
    return low, high, peak_time


def screen(dt):
    d,e = np.meshgrid(np.arange(90,151)/1000, np.arange(5,41)/1000)
    u, v = np.full_like(d, .1813178663), np.full_like(d, .2)
    for _ in range(4):
        u, v, _ = integrate_period(u, v, .8, .8, d, e, dt)
    a, b, _ = span(u, v, 0, 10)
    c, f, _ = span(u, v, 25, 35)
    _, peak, ptime = span(u, v, 0, 35)
    score = np.minimum.reduce([a-U, c-U, V-b, V-f, peak-V])
    hit = (score>0)&(u+v<KV)
    idx = np.unravel_index(np.argmax(np.where(hit,score,-np.inf)), d.shape)
    assert (d[idx],e[idx]) == PARAMS
    fields = dict(delta=d,eta=e,uW=u,vW=v,min_u_short=a,min_u_terminal=c,
                  peak_short=b,peak_terminal=f,peak_full=peak,s_peak=ptime,clearance=score,hit=hit)
    if dt == DT[-1]:
        save("cessation_search", [{k:x[i] for k,x in fields.items()} for i in np.ndindex(d.shape)])
    return [(float(d[i]),float(e[i])) for i in zip(*np.where(hit))]


def evaluate(delta, eta, dt):
    u, v = np.full(len(PAIRS), .1813178663), np.full(len(PAIRS), .2)
    uW, vW, J = np.zeros((3,len(u)))
    for j,(m,b) in enumerate(CONTROLS,1):
        u,v,cost = integrate_period(u,v,m,b,delta,eta,dt)
        J += cost
        at_stop = FINISH == 6.25*j
        uW[at_stop],vW[at_stop] = u[at_stop],v[at_stop]
    assert np.max(abs(np.stack(state(uW,vW,50-FINISH))-np.stack((u,v)))) < 1e-8
    length = 60-FINISH
    x,y = state(uW,vW,length)
    a,b,_ = span(uW,vW,0,10)
    c,d,_ = span(uW,vW,50-FINISH,length)
    lo,hi,tp = span(uW,vW,0,length)
    su,sv = times(uW,vW,U,V,K,KV,1.,-.005,length)
    checku = state(uW,vW,su)[0]
    checkv = state(uW,vW,sv)[1]
    ok = lambda u,v: (u>=U)&(v<=V)
    ep = ok(uW,vW)&ok(x,y)
    both = ok(a,b)&ok(c,d)
    full = ok(lo,hi)
    timed = ok(checku,checkv)
    assert np.array_equal(timed,full)
    assert np.all(~full|both) and np.all(~both|ep)
    if (delta,eta)==PARAMS and dt==DT[-1]:
        save("cessation_schedules",[
            dict(removal=m,planting=bseq,W=FINISH[i],uW=uW[i],vW=vW[i],J=J[i],
                 min_u=lo[i],max_v=hi[i],s_peak=tp[i],su=su[i],sv=sv[i],v_sv=checkv[i],
                 short_peak=b[i],terminal_peak=d[i],endpoints=ep[i],windows=both[i],full=full[i],timed=timed[i])
            for i,(m,bseq) in enumerate(PAIRS)])
    summary, test = [], []
    for rule,mask in [('endpoints',ep),('windows',both),('full',full)]:
        ids = np.flatnonzero(mask)
        idx = ids[np.argsort(J[ids])]
        i = idx[0] if len(ids) else None
        summary.append(dict(delta=delta,eta=eta,dt=dt,rule=rule,passed=len(ids),
             removal=PAIRS[i][0] if i is not None else "",planting=PAIRS[i][1] if i is not None else "",
             W=FINISH[i] if i is not None else "",J=J[i] if i is not None else "",
             gap=J[idx[1]]-J[i] if len(ids)>1 else ""))
        test.append((ids.tolist(),i))
    return summary,test


def main():
    saved = None
    answers = []
    old = {}
    for dt in DT:
        hits = screen(dt)
        assert saved is None or saved==hits
        saved = hits
        for d,e in hits:
            entries,checks = evaluate(d,e,dt)
            if dt!=DT[0]:
                assert old[d,e]==checks
            old[d,e]=checks
            answers.extend(entries)
            print(dt,d,e,[(r['rule'],r['passed'],r['removal'],r['planting'],r['J']) for r in entries])
    save("cessation_decisions", answers)
    checks = []
    for dt in DT:
        src = [r for r in read(ROOT/'data/invasion_regimes.csv')
               if float(r['lambda_v'])==.425 and float(r['dt'])==dt]
        z = min(float(r['u_W'])+float(r['v_W']) for r in src)
        assert len(src)==4900 and z>1-.425/(1.5*.8813178663)
        checks.append(dict(dt=dt,states=len(src),min_total=z))
    save('cessation_original',checks)


if __name__=='__main__':
    main()
