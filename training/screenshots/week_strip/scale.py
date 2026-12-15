import pickle,numpy as np,sys,json
sys.path.insert(0,'.'); import strip
R=strip.R
shots,_=pickle.load(open('db.pkl','rb'))
def info(key):
    r=R[shots[key]['n']]; cols=r['cols']
    w=float(np.median([c[1]-c[0] for c in cols[1:6]])); span=int(cols[-1][1]-cols[0][0]); last=int(cols[-1][1]-cols[-1][0])
    pitch=float(np.median(np.diff([a for a,b in r['rows']]))) if len(r['rows'])>1 else 114.0
    return w,span,last,pitch
S={}
ok=[k for k,s in shots.items() if s.get('status')=='ok']
for k in ok:
    w,span,last,pitch=info(k)
    if last<0.95*w: S[k]=(round(span/2341,3),'end-visible')
def corr_at(A,B,a):
    sa,_=strip.strips(A); sb,_=strip.strips(B); cs=[]
    for row in sa:
        if row not in sb: continue
        xa=np.arange(len(sa[row])); xb=np.round(a*xa).astype(int); okk=xb<len(sb[row])
        yb=np.full(len(xa),np.nan); yb[okk]=sb[row][xb[okk]]
        m=np.isfinite(sa[row])&np.isfinite(yb)
        if m.sum()>300 and np.std(sa[row][m])>0.5: cs.append(np.corrcoef(sa[row][m],yb[m])[0,1])
    return float(np.mean(cs)) if cs else np.nan
bymonth={}
for k in ok: bymonth.setdefault(shots[k]['month'],[]).append(k)
for k in ok:
    if k in S: continue
    w,span,last,pitch=info(k); zoom=pitch/114.0
    refs=[b for b in bymonth[shots[k]['month']] if b in S and S[b][1]=='end-visible']
    cands=[zoom*f for f in (1.0,0.9)]
    if not refs: S[k]=(None,'no-ref cands %s'%cands); continue
    B=refs[0]; sc=[(corr_at(k,B,S[B][0]/c),c) for c in cands]
    best=max(sc); S[k]=(round(best[1],3),'fit vs %s corr %.3f (other %.3f)'%(B[5:],best[0],min(sc)[0]))
pickle.dump(S,open('scale.pkl','wb'))
from collections import Counter
print(Counter((v[0],v[1].split(' ')[0]) for v in S.values()))
for k,v in sorted(S.items()):
    if v[1].startswith('fit') or v[0] is None: print(k[5:],shots[k]['month'],info(k)[:2],v)
