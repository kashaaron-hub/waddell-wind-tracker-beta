import pickle,numpy as np,sys,os
from PIL import Image
sys.path.insert(0,'.'); import rd2
R=pickle.load(open('rd2.pkl','rb'))
def bigchart(n):
    r=R[n]; a=np.asarray(Image.open(rd2.D+n).convert('RGB')).astype(int)
    ys=r['rows'][-1][1]+60
    sub=a[ys:]
    dark=(sub.max(axis=2)<60)
    # horizontal dark runs
    best=[]
    for y in range(sub.shape[0]):
        rr=rd2.runs(dark[y],600)
        if rr: best.append((y,rr[0][0],rr[-1][1]))
    if not best: return None
    # group rows by y
    ys_=[b[0] for b in best]
    groups=[]; 
    for b in best:
        if groups and b[0]-groups[-1][-1][0]<=1: groups[-1].append(b)
        else: groups.append([b])
    # baseline = thickest group
    g=max(groups,key=len); 
    if len(g)<3: return None
    yb=g[0][0]; xl=min(b[1] for b in g); xr=max(b[2] for b in g)
    lines=[gg[0][0] for gg in groups if len(gg)<3 and gg[0][0]<yb]
    sp=np.median(np.diff(sorted(lines))) if len(lines)>=2 else None
    reg=sub[:yb, xl:xr]
    navy=((reg[...,2]-reg[...,0])>=40)&(reg[...,0]<=130)&(abs(reg[...,0]-reg[...,1])<=8)
    tr=np.full(xr-xl,np.nan)
    for x in range(xr-xl):
        yy=np.where(navy[:,x])[0]
        if len(yy): tr[x]=(yb-yy.min())/(sp or 100)*10
    return dict(xl=int(xl),xr=int(xr),yb=int(yb+ys),sp=sp,lines=len(lines),tr=tr,x0=int(r['cols'][0][0]))
if __name__=='__main__':
    for key in sys.argv[1:]:
        n=[k for k in R if key in k][0]; b=bigchart(n)
        if b is None: print(key,None); continue
        print(key,{k:v for k,v in b.items() if k!='tr'},'W',len(b['tr']),'finite',np.isfinite(b['tr']).mean().round(2),'max',np.nanmax(b['tr']).round(1))
