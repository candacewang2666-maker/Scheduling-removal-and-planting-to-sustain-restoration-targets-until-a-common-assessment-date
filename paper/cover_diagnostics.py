"""Paired 2010 absolute errors and weighted log-ratio diagnostics.
Fit parameters are read from california_forecast.py outputs. No refit on 2010.
"""
from pathlib import Path
import numpy as np
import pandas as pd
data=Path(__file__).resolve().parent/'data'
out=data/'checks'
out.mkdir(exist_ok=True)
w=pd.read_excel(data/'priority.xlsx',sheet_name='AllData').set_index('Plot',verify_integrity=True)
x=w[w.Trt.isin(['P','NP'])].copy()
pred=pd.read_csv(data/'annual_forecast_plots.csv',index_col='Plot').loc[x.index]
assert len(x)==51
u,v=[x[[f'{col} Cover {y}' for y in (2008,2009,2010)]].to_numpy(float).T/100 for col in ('Native','Annual')]
print('over capacity',((u+v)>1+1e-12).sum(axis=1))
fits=pd.read_csv(data/'annual_forecast_fits.csv').set_index('method')
def both(i,j,rate,clock):
    a,b=i.copy(),j.copy()
    def f(x,y):
        G=.8813178663*(1-x-y)
        return (rate*G-.5)*x,(1.5*G-.3)*y
    dt=clock/288
    for _ in range(576):
        p,q=f(a,b)
        c,d=f(a+p*dt/2,b+q*dt/2)
        g,h=f(a+c*dt/2,b+d*dt/2)
        j,k=f(a+g*dt,b+h*dt)
        a+=dt*(p+2*c+2*g+j)/6
        b+=dt*(q+2*d+2*h+k)/6
    return a,b
rows=[]
plots=x[['Trt','Species']].copy()
plots['native2010']=u[2]*100
plots['exotic2010']=v[2]*100
for key in ['model','wide','carry09']:
    if key!='carry09':
        rate=2*float(fits.loc[key,'growth_factor'])
        clock=float(fits.loc[key,'yearscale'])
        a,b=both(np.minimum(u[0],1-v[0]),v[0],rate,clock)
        assert np.max(abs(100*b-pred[key].values))<1e-8
    else:a,b=u[1],v[1]
    plots[key+'_native']=a*100
    plots[key+'_exotic']=b*100
    rows.append(dict(method=key,n=len(a),native_mae=abs(a-u[2]).mean()*100,exotic_mae=abs(b-v[2]).mean()*100))
print(rows)
pd.DataFrame(rows).to_csv(out/'dual_mae.csv',index=False)
plots.to_csv(out/'dual_plots.csv')
for adjust in ('exclude','normalize'):
    i,j=u[1:].copy(),v[1:].copy()
    valid=(i>0)&(j>0)
    if adjust=='normalize':
        scale=np.maximum(i+j,1)
        i/=scale
        j/=scale
    else:valid&=(i+j<=1+1e-12)
    take=valid.all(axis=0)
    ratio=np.log(j[:,take])-.5*np.log(i[:,take])
    change=ratio[1]-ratio[0]
    print(adjust,len(change),min(change),np.median(change),max(change),sum(change> -1.2))
    d=x.loc[take,['Trt','Species']].copy()
    d['change']=change
    d['residual']=change+1.2
    d.to_csv(out/('logratio_'+adjust+'.csv'))
