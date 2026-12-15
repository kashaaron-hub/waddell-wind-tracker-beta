"""Robust month-view reader: own row/col geometry, per-cell traces resampled to 288 (5-min)."""
import json,os,sys,pickle,calendar
from datetime import date,timedelta
sys.path.insert(0,'wwt/training/screenshots')
import read_month as rm, numpy as np
from PIL import Image
D=os.path.expanduser('~/mnt/Desktop/')
N=288
def runs(m,minlen):
    m=np.concatenate([[False],m,[False]]); d=np.diff(m.astype(int)); s=np.where(d==1)[0]; e=np.where(d==-1)[0]
    return [(a,b) for a,b in zip(s,e) if b-a>=minlen]
def geometry(a,box):
    R,G,B=a[...,0],a[...,1],a[...,2]
    bg,fill=rm.masks(a)
    yel=(R>=235)&(G>=225)&(B<=215)&(B>=120)&(R-B>=30)
    neu=(abs(R-G)<=3)&(abs(G-B)<=3)&(R>=215)&(R<=239)
    cell=bg|fill|yel|neu
    y0,y1,x0,x1=box
    cols=runs(cell[y0:y1].mean(0)>0.3,90)
    cols=[c for c in cols if c[1]-c[0]>=100]
    if not cols: return None
    w=np.median([c[1]-c[0] for c in cols])
    cols=[c for c in cols if (c[1]-c[0])<1.1*w and (c[1]-c[0])>0.6*w]
    xs=np.zeros(a.shape[1],bool)
    for c in cols: xs[c[0]:c[1]]=True
    white=(R>=250)&(G>=250)&(B>=250)
    prof=(~white)[:,xs].mean(1)
    rows=runs(prof>0.6,40)
    if not rows: return None
    inb=[r[1]-r[0] for r in rows if r[0]>=y0-5 and r[1]<=y1+5]
    h=np.median(inb or [r[1]-r[0] for r in rows])
    rows=[r for r in rows if r[1]>y0-8*h and r[0]<y1+8*h]
    full=sorted(r for r in rows if abs((r[1]-r[0])-h)<0.12*h)
    cut=[r for r in rows if (r[1]-r[0])<0.88*h]
    # longest chain of rows at constant pitch that overlaps the box
    chains=[[full[0]]] if full else []
    for r in full[1:]:
        if (r[0]-chains[-1][-1][0])<1.5*h: chains[-1].append(r)
        else: chains.append([r])
    chains=[c for c in chains if c[-1][1]>y0 and c[0][0]<y1]
    if not chains: return None
    chain=max(chains,key=len)
    topcut=any(c[1]<=chain[0][0] and chain[0][0]-c[1]<0.3*h for c in cut)
    botcut=any(c[0]>=chain[-1][1] and c[0]-chain[-1][1]<0.3*h for c in cut)
    return cols,chain,dict(topcut=topcut,botcut=botcut,yel=yel,fill=fill,h=float(h),w=float(w))
def samp(v,W):
    return np.array([np.nan if x is None else x for x in v],np.float32)
def cell_read(sub,f):
    if f.sum()<50: return dict(kind='calm')
    grey=((abs(sub[...,0]-sub[...,1])<=2)&(sub[...,0]>=220)&(sub[...,0]<=234)&(abs(sub[...,2]-sub[...,0])<=2))
    frac=grey.sum(axis=1)/np.maximum(1,(~f).sum(axis=1))
    ly=[]
    for y in [y for y in range(len(frac)) if frac[y]>0.3]:
        if not ly or y-ly[-1][-1]>2: ly.append([y])
        else: ly[-1].append(y)
    ly=[sum(v)/len(v) for v in ly]
    base=max(np.where(f.any(axis=1))[0])
    sp=zero=None
    if len(ly)>=2:
        sp=float(np.median(np.diff(sorted(ly)))); zero=max(ly)
        while zero<base-3: zero+=sp
    W=sub.shape[1]
    navy=((sub[...,2]-sub[...,0])>=40)&(sub[...,0]<=130)&(abs(sub[...,0]-sub[...,1])<=8)
    red=(sub[...,0]>=200)&(sub[...,1]<=110)&(sub[...,2]<=110)
    grn=((sub[...,1]>=145)&(sub[...,1]<=195)&(sub[...,0]>=95)&(sub[...,0]<=165)&(sub[...,2]<=125)&(sub[...,1]-sub[...,0]>=15))
    def top(m,off):
        any_=m.any(axis=0); y=np.where(any_,m.argmax(axis=0)+off,np.nan); return y.astype(np.float32)
    ya=top(navy,1.5); yf=top(f,0.0); ya=np.where(np.isfinite(ya),ya,yf)
    yg=top(red,1.0); yl=top(grn,1.0)
    both=np.where(np.isfinite(yg)&np.isfinite(yl),(yg+yl)/2,np.where(np.isfinite(yg),yg,yl))
    ya=np.where(np.isfinite(ya),ya,both)
    return dict(kind='ok',ya=ya,yg=yg,yl=yl,sp=sp,zero=zero,nl=len(ly),H=sub.shape[0],W=W,base=int(base))
def one(x):
    n,box=x
    a=np.asarray(Image.open(D+n).convert('RGB')).astype(int)
    g=geometry(a,box)
    if g is None: return n,None
    cols,rows,info=g
    cells=[]
    for ri,(ra,rb) in enumerate(rows):
        for ci,(ca,cb) in enumerate(cols):
            sub=a[ra:rb,ca:cb]; f=info['fill'][ra:rb,ca:cb]
            if info['yel'][ra:rb,ca:cb].mean()>0.3: c=dict(kind='hl')
            else: c=cell_read(sub,f)
            c['r']=ri; c['c']=ci; cells.append(c)
    for ri in range(len(rows)):
        cs=[c for c in cells if c['r']==ri and c['kind']=='ok']
        good=[c for c in cs if c['sp']]
        if not good:
            for c in cs: c['kind']='noscale'
            continue
        sp=float(np.median([c['sp'] for c in good])); zero=float(np.median([c['zero'] for c in good]))
        for c in cs:
            c['rsp']=sp; c['rzero']=zero
            for k,y in (('avg','ya'),('gust','yg'),('lull','yl')):
                c[k]=((zero-c.pop(y))/sp*10).astype(np.float32)
            if c['sp'] is None: c['sp']=sp
    return n,dict(cols=cols,rows=rows,topcut=info['topcut'],botcut=info['botcut'],h=info['h'],w=info['w'],cells=cells,shape=a.shape[:2])
if __name__=='__main__':
    from multiprocessing import Pool
    g=json.load(open('grid.json'))
    with Pool(4) as p: out=p.map(one,[(n,b) for n,b in g],chunksize=2)
    pickle.dump(dict(out),open('rd2.pkl','wb'))
    for n,o in sorted(out):
        if o is None: print(n,'FAIL'); continue
        from collections import Counter
        k=Counter(c['kind'] for c in o['cells'])
        print(n[11:33].replace(' ',''),len(o['rows']),'x',len(o['cols']),'top' if o['topcut'] else '','bot' if o['botcut'] else '',dict(k),round(o['h']),round(o['w']))
