"""Strip model: each row is one continuous week. t(x) = (x-b0)/P days from Sunday 00:00, P scaled by zoom."""
import pickle,numpy as np,sys,json
from datetime import date,timedelta
sys.path.insert(0,'.'); import db
R=pickle.load(open('rd2.pkl','rb'))
shots,_=pickle.load(open('db.pkl','rb'))
SC=pickle.load(open('scale.pkl','rb'))
N=288
def zoom_of(r):
    w=np.median([c[1]-c[0] for c in r['cols'][1:6]])
    gap=np.median([r['cols'][i+1][0]-r['cols'][i][1] for i in range(len(r['cols'])-1)])
    return w,gap
def day_series(P=338.7,b0=1.5,keys=None,field='avg'):
    """returns dict date -> list of (shotkey, arr288, step, col) using absolute strip coordinates"""
    out={}
    for key,s in shots.items():
        if s.get('status')!='ok': continue
        if keys and key not in keys: continue
        r=R[s['n']]; w,gap=zoom_of(r)
        z=SC.get(key,(None,))[0]
        if z is None:
            span=int(r['cols'][-1][1]-r['cols'][0][0])
            z={2147:1.0,1869:0.9}.get(span)
        if z is None: continue
        Pz=P*z; x0=r['cols'][0][0]; fs=db.first_sunday(s['month'])
        steps={i:db.row_step(s['n'],i,r['cells'])[0] for i in range(len(r['rows']))}
        for row in range(len(r['rows'])):
            L=int(7*Pz)+10; strip=np.full(L,np.nan)
            for c in r['cells']:
                if c['r']!=row or c['kind']!='ok': continue
                ca=r['cols'][c['c']][0]-x0; v=np.asarray(c[field],float); e=min(L,ca+len(v))
                if e>ca: strip[ca:e]=v[:e-ca]
            st=(steps[row] or 10)/10
            for d in range(7):
                xs=b0*z+(d+(np.arange(N)+0.5)/N)*Pz
                xi=np.round(xs).astype(int); ok=(xi>=0)&(xi<L)
                a=np.full(N,np.nan); a[ok]=strip[xi[ok]]
                if np.isfinite(a).sum()>=0.5*N:
                    out.setdefault(str(fs+timedelta(days=row*7+d)),[]).append((key,a*st,steps[row],d,z))
    return out
if __name__=='__main__':
    o=day_series(); print(len(o)); pickle.dump(o,open('series.pkl','wb'))
