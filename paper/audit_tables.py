"""Check counts in the homogeneous screen, paired windows, profile and sensitivity tables."""
from spatial_checks import DATA,OUT,write,geom
import numpy as np
import csv

def load(name):
    with (DATA/(name+'.csv')).open() as f:return list(csv.DictReader(f))

def screen():
    rows=load('invasion_regimes')
    A=2*geom(16,.125)[0].mean()
    K=1-.5/A
    def logistic(y,k,L):
        z=A*k*L
        scale=np.divide(np.expm1(z),z,out=np.ones_like(y),where=z!=0)
        return y*np.exp(z)/(1+A*L*y*scale)
    result=[]
    for dt in (.125,.0625):
        d=[s for s in rows if float(s['dt'])==dt and float(s['lambda_v'])==.3]
        u,v,W=np.array([[float(s[k]) for s in d] for k in ('u_W','v_W','W')])
        full=np.array([s['full']=='True' for s in d])
        short=np.array([s['short']=='True' for s in d])
        ok=(u>=.65)&(v<=.05)
        reject=ok&(np.log(.05/v)+.75*np.log(u/.65)<.075*(60-W))
        def test(L):
            vmax=v*np.maximum(1,np.exp(.075*L)*(logistic(u,K,L)/u)**.75)
            floor=np.maximum(0,np.minimum(u,K-vmax))
            y=u.copy()
            z=v.copy()
            for j in range(4):
                c=v*np.exp(.075*L*j/4)*(floor/u)**.75
                y=logistic(y,K-c,L/4)
                z=np.maximum(z,v*np.exp(.075*L*(j+1)/4)*(y/u)**.75)
            assert (z<=vmax+1e-10).all() and K-.05>=.65
            return ok&(vmax<=.05),ok&(z<=.05)
        simple,refined=test(60-W)
        a,b=test(10.)
        assert np.all(~refined|full) and np.all(~full|(~reject&ok)) and np.all(~b|short)
        counts=[sum(~ok),sum(reject),sum(simple),sum(refined),sum(ok&~reject&~refined),sum(full),
                sum(short&~full),sum(a&reject),sum(b&reject)]
        assert counts==[948,3937,6,9,6,13,311,252,304],counts
        result.append(dict(dt=dt,**dict(zip('fail_W additional_fail simple refined unresolved full short_only simple_warning refined_warning'.split(),counts))))
    write('screening',result)
    baseline=[r for r in load('assessment_windows') if r['n']=='16' and float(r['loss'])==.3 and float(r['pulse'])==0]
    h=[s for s in d if s['full']=='True']
    keys=lambda a,k:{(r['removal'],r['planting']) for r in a if r[k]=='True'}
    x,y=keys(baseline,'full'),keys(h,'full')
    assert x-y=={('00001111','00111001')} and y<=x and len(x)==14
    assert len(keys(baseline,'short')-keys(d,'short'))==7 and keys(d,'short')<=keys(baseline,'short')
    short=[r for r in baseline if r['short']=='True' and r['full']=='False']
    assert len(short)==317 and sum(float(r['first_v'])>50 for r in short)==289
    for H,nshort,nfull in [(5,1423,424),(10,331,14),(20,10,0)]:
        rec=baseline if H==10 else [r for r in load('assessment_other_horizons') if float(r['H'])==H]
        assert len(rec)==4900 and len(keys(rec,'full'))==nfull and keys(rec,'full')==keys(rec,'terminal') and len(keys(rec,'short'))==nshort
    print('Screening, timing and spatial pair checks passed.')

def compare():
    env=load('checks/envelopes')
    for case,n,crude in [('baseline',4,0),('amplitude04',0,0),('uniform',13,13)]:
        for typ,count in [('profile',n),('extrema',crude)]:
            groups=[{r['b'] for r in env if r['scenario']==case and r['method']==typ and r['passes']=='True' and float(r['dt'])==dt} for dt in (.0125,.025)]
            assert groups[0]==groups[1] and len(groups[0])==count
    rows=load('checks/sensitivity')
    assert [(int(s['full']),int(s['short'])) for s in rows]==[(14,331),(14,347),(13,324),(4900,4900),(0,1),(3,202),(44,721),(0,64),(408,1388),(14,334),(13,328),(7,295)]
    assert [int(s['full']) for s in load('checks/worst_case')]==[14,6,4,1,0,0]
    print('Sensitivity, robust corners and profile counts checked.')
if __name__=='__main__':screen();compare()
