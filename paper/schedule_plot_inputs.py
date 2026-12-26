"""Reconstruct or audit the inputs to plot_schedule_figures.py.
Default: check without editing. --write regenerates the files in data/."""
import csv
import sys
import numpy as np
from spatial_checks import DATA,simulate
pairs=[('11110000','11110000'),('00001111','00001111'),('00001111','10011100')]
_,_,_,track=simulate(pairs,trace=True)
for i,label in enumerate('ELO'):
    p=DATA/f'trajectory_{label}_n16.npz'
    values=dict(time=np.arange(481)*.125,u=track[:,0,i],v=track[:,1,i])
    if '--write' in sys.argv:np.savez(p,**values)
    with np.load(p) as z:
        for key,vec in values.items():np.testing.assert_allclose(z[key],vec,atol=1e-9,rtol=0)
rows=[]
with (DATA/'assessment_windows.csv').open() as f:
    for s in csv.DictReader(f):
        if (s['n'],float(s['dt']),float(s['loss']),float(s['pulse']),s['full'])==('16',.125,.3,0.,'True'):
            u=float(s['min_u'])-.65
            v=.05-float(s['peak_v'])
            rows.append(dict(n=16,m=s['removal'],b=s['planting'],J50=float(s['J']),min_slack=min(u,v),native_slack=u,invader_slack=v))
rows.sort(key=lambda x:x['J50'])
for r in rows:
    r['pareto']=not any(s['J50']<=r['J50'] and s['min_slack']>=r['min_slack'] and
        (s['J50']<r['J50'] or s['min_slack']>r['min_slack']) for s in rows)
assert len(rows)==14 and sum(s['pareto'] for s in rows)==6
p=DATA/'feasible_baseline.csv'
if '--write' in sys.argv:
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
with p.open() as f:
    old=list(csv.DictReader(f))
assert len(old)==len(rows)
for a,b in zip(rows,old):
    for k,v in a.items():
        if isinstance(v,float):assert abs(v-float(b[k]))<1e-9
        else:assert str(v)==b[k]
print('Checked E, L and O at 481 times and six nondominated schedules among 14 feasible pairs.')
