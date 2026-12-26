"""Change the time partition at fixed project length, dose and activation rate."""
from itertools import combinations, product
import csv
import numpy as np
from joint_control import solver, ROOT, RATE
from joint_control_frontier import NATIVE_MIN, INVADER_MAX

def calculate(dt):
    sequences = ["".join("1" if i in on else "0" for i in range(6)) for on in combinations(range(6),3)]
    pairs = list(product(sequences, repeat=2))
    last = np.array([max(m.rfind("1"), b.rfind("1"))+1 for m,b in pairs])
    start, step = solver(16,dt)
    state = np.repeat(start,len(pairs),axis=0)
    per_slot = round(50/(6*dt))
    assert np.isclose(per_slot*6*dt,50)
    stop = last*per_slot
    final = 6*per_slot
    nfollow = round(10/dt)
    margins = np.full((3,len(pairs)),np.inf)
    cost = np.zeros(len(pairs))
    for ix in range(final+nfollow+1):
        u,v = state.mean((2,3)).T
        margin = np.minimum(u-NATIVE_MIN,INVADER_MAX-v)
        masks = [(ix>=stop)&(ix<=stop+nfollow),np.full(len(pairs),ix>=final),ix>=stop]
        for values,mask in zip(margins,masks):
            values[mask] = np.minimum(values[mask],margin[mask])
        if ix <= final:
            cost += v*dt*(0.5 if ix in (0,final) else 1)
        if ix == final+nfollow: break
        slot = ix//per_slot
        if ix%per_slot == 0:
            controls = [np.array([RATE if slot<6 and p[j][slot]=="1" else 0 for p in pairs])[:,None,None] for j in (0,1)]
        state = step(state,*controls,0)
    for name,values in zip(("W","T","full","both"),[*margins,np.minimum(margins[0],margins[1])]):
        eligible = np.flatnonzero(values>=0)
        ranked = sorted(eligible,key=lambda i: cost[i])
        yield (dt,name,len(pairs),len(eligible),*((*pairs[ranked[0]],cost[ranked[0]]) if ranked else ("","","")))

if __name__ == "__main__":
    with (ROOT/"six_slot_check.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("dt","rule","candidates","passed","m","b","J"))
        for dt in (1/12,1/24):
            writer.writerows(calculate(dt))
