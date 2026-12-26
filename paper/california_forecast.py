"""Exploratory 2010 hindcast of annual grass cover. Run with numpy, pandas and openpyxl."""
from pathlib import Path
from itertools import product
import hashlib
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent / 'data'
book = root/'priority.xlsx'
assert hashlib.md5(book.read_bytes()).hexdigest() == '5d61bea85e82d5bd3875b7210602edaa'
f = pd.read_excel(book, sheet_name='AllData').set_index('Plot', verify_integrity=True)
f = f.loc[f.Trt.isin(['P', 'NP'])].copy()
assert f.groupby('Trt').size().to_dict()=={'NP':32,'P':19}
v0 = f['Annual Cover 2008'].to_numpy()/100
raw_u = f['Native Cover 2008'].to_numpy()/100
y09 = f['Annual Cover 2009'].to_numpy()
assert np.isfinite(np.c_[v0,raw_u,y09]).all()
# Grid used in the earlier California analysis; time in model units per year.
grid = np.array(list(product([.5,1,2,4,12,18,24],[.5,1,1.5,2,2.5,3,4])))
clock, growth = grid.T
regular = (clock<=12)&(growth<=2)
base = regular & (growth==1)

def simulate(u0,v0,steps):
    u = np.broadcast_to(u0,(len(grid),len(v0))).copy()
    v = np.broadcast_to(v0,u.shape).copy()
    dt = clock[:,None]/steps
    def rhs(a,b):
        g = .8813178663*(1-a-b)
        return a*(2*growth[:,None]*g-.5), b*(1.5*g-.3)
    series = []
    for year in range(2):
        for step in range(steps):
            a,b = rhs(u,v)
            c,d = rhs(u+dt*a/2,v+dt*b/2)
            e,h = rhs(u+dt*c/2,v+dt*d/2)
            j,k = rhs(u+dt*e,v+dt*h)
            u += dt*(a+2*c+2*e+j)/6
            v += dt*(b+2*d+2*h+k)/6
        assert np.isfinite(u+v).all() and min(u.min(),v.min())>=0 and (u+v).max()<=1.000001
        series.append(v.copy()*100)
    return np.stack(series,axis=-1)

def fit(bank,train,eligible):
    loss = np.abs(bank[:,train,0]-y09[train]).mean(axis=1)
    return np.argmin(np.where(eligible,loss,np.inf))

all_plots = np.ones(len(f),bool)
# Preserve the observed response at initialization; project its competitor to available space.
u0 = np.minimum(raw_u,1-v0)
bank = simulate(u0,v0,288)
assert np.max(abs(bank-simulate(u0,v0,576)))<.001
scale = np.maximum(1,raw_u+v0)
rescaled = simulate(raw_u/scale,v0/scale,288)
pred = f[['Species','Trt']].copy()
fits = []
for name,options,data in [('model',regular,bank),('fixed_growth',base,bank),
                          ('wide',np.ones(len(grid),bool),bank),('rescale',regular,rescaled)]:
    i = fit(data,all_plots,options)
    pred[name] = data[i,:,1]
    fits.append([name,'all',*grid[i],abs(data[i,:,0]-y09).mean()])
for sp in sorted(f.Species.unique()):
    test = (f.Species==sp).to_numpy()
    i = fit(bank,~test,regular)
    pred.loc[test,'species_holdout'] = bank[i,test,1]
    fits.append(['species_holdout',sp,*grid[i],abs(bank[i,~test,0]-y09[~test]).mean()])
pred['carry09'] = y09
pred['carry08'] = 100*v0
# Constant annual survival fraction calibrated to mean decline in 2008-09.
ratio = y09.mean()/(100*v0.mean())
pred['ratio_from08'] = np.clip(100*v0*ratio**2,0,100)
methods = pred.columns.difference(['Species','Trt'])
pred['observed'] = f['Annual Cover 2010']
assert pred.notna().all().all()
rows = []
for name in ['observed',*methods]:
    err = pred[name]-pred.observed
    means = pred.groupby('Trt')[name].mean()
    rows.append([name,means.NP,means.P,means.NP-means.P,err.abs().mean(),np.sqrt((err**2).mean()),err.mean()])
summary = pd.DataFrame(rows,columns=['method','NP','P','gap','mae','rmse','bias'])
summary.to_csv(root/'annual_forecast_summary.csv',index=False)
pred.to_csv(root/'annual_forecast_plots.csv')
fits = pd.DataFrame(fits,columns=['method','held_species','yearscale','growth_factor','train_mae'])
fits.to_csv(root/'annual_forecast_fits.csv',index=False)
print(summary.round(3).to_string(index=False));print(fits.round(3).to_string(index=False))
