import pickle,numpy as np,sys
from collections import Counter,defaultdict
sys.path.insert(0,'.'); import series
D=slice(120,234)
def build():
    out={}
    S={f:series.day_series(field=f) for f in ('avg','gust','lull')}
    stats=[]
    for d,L in S['avg'].items():
        L=[(k,a,st,col,z) for (k,a,st,col,z) in L]
        # prefer zoom 1.0 reads; use others only where needed
        A=np.array([x[1] for x in L]); z=np.array([x[4] for x in L])
        med=np.nanmedian(A,axis=0)
        # pairwise disagreement in the daytime window
        dis=[]
        for i in range(len(L)):
            m=np.isfinite(A[i][D])&np.isfinite(med[D])
            if m.sum()>30: dis.append(float(np.mean(np.abs(A[i][D][m]-med[D][m]))))
        rec=dict(mph=med,n=len(L),shots=[x[0] for x in L],steps=[x[2] for x in L],maxdis=max(dis) if dis else None,
                 cov=float(np.isfinite(med[D]).mean()))
        for f in ('gust','lull'):
            G=np.array([x[1] for x in S[f].get(d,[])]) if S[f].get(d) else None
            rec[f]=np.nanmedian(G,axis=0) if G is not None and len(G) else np.full(288,np.nan)
        out[d]=rec
    return out
if __name__=='__main__':
    import warnings; warnings.filterwarnings('ignore')
    o=build(); pickle.dump(o,open('merged.pkl','wb'))
    s=[d for d in o if '04'<=d[5:7]<='09']
    full=[d for d in s if o[d]['cov']>=0.85]
    print('summer dates any',len(s),'daytime cov>=85%',len(full))
    md=np.array([o[d]['maxdis'] for d in full if o[d]['n']>1 and o[d]['maxdis'] is not None])
    print('multi-read days',len(md),'max disagreement vs median: p50 %.2f p90 %.2f p99 %.2f, >2mph: %d'%(np.percentile(md,50),np.percentile(md,90),np.percentile(md,99),(md>2).sum()))
    bad=sorted([(round(o[d]['maxdis'],1),d,o[d]['n'],o[d]['steps']) for d in full if o[d]['maxdis'] and o[d]['maxdis']>2],reverse=True)
    print(bad[:25])
    print('mixed steps:',[(d,o[d]['steps']) for d in full if len(set(o[d]['steps']))>1][:20])
    print('have by month:',sorted(Counter(d[:7] for d in full).items()))
    print('missing by month:',Counter(d[:7] for d in s if o[d]['cov']<0.85))
