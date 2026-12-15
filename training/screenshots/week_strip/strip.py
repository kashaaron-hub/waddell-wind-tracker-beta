import pickle,numpy as np,sys,json
R=pickle.load(open('rd2.pkl','rb'))
def strips(key):
    n=[k for k in R if key in k][0]; r=R[n]; x0=r['cols'][0][0]; out={}
    for c in r['cells']:
        if c['kind']!='ok': continue
        ca,cb=r['cols'][c['c']]
        s=out.setdefault(c['r'],np.full(r['cols'][-1][1]-x0+400,np.nan))
        v=c['avg']; s[ca-x0:ca-x0+len(v)]=v
    return out,r
def fit(A,B,rows=None):
    sa,ra=strips(A); sb,rb=strips(B)
    best=None
    for a in np.arange(0.70,1.45,0.005):
        for b in range(-40,41,4):
            cs=[]
            for row in sa:
                if row not in sb: continue
                xa=np.arange(len(sa[row])); xb=a*xa+b
                ok=(xb>=0)&(xb<len(sb[row])-1)
                yb=np.full(len(xa),np.nan); yb[ok]=sb[row][np.round(xb[ok]).astype(int)]
                m=np.isfinite(sa[row])&np.isfinite(yb)
                if m.sum()>300: cs.append(np.corrcoef(sa[row][m],yb[m])[0,1])
            if cs:
                c=np.mean(cs)
                if best is None or c>best[0]: best=(round(float(c),3),round(float(a),3),b,len(cs))
    return best
if __name__=='__main__':
    for p in sys.argv[1:]:
        a,b=p.split(','); print(a,'|',b,fit(a,b))
