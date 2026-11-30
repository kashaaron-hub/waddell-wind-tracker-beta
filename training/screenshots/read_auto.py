import sys, json; sys.path.insert(0,'/tmp/ik')
import numpy as np
from PIL import Image
import read_ik2
from datetime import date
def masks(fid):
    a=np.asarray(Image.open(f"/mnt/user-data/uploads/{fid}-image.png").convert("RGB")).astype(int)
    R,G,B=a[...,0],a[...,1],a[...,2]
    return a,((abs(R-237)<=2)&(abs(G-237)<=2)&(abs(B-237)<=2))|((B>=240)&(R>=200)&(R<=222)&(abs(R-G)<=3))
def bounds(m):
    rows=np.where(m[:, 900:3000].mean(axis=1)>0.3)[0]; y0=int(rows.min())-15
    c=np.where(m[y0:y0+700].mean(axis=0)>0.2)[0]
    return (y0, y0+710, int(c.min())-15, int(c.max())+15)
def steps_for(fid, rows, b):
    g=np.asarray(Image.open(f"/mnt/user-data/uploads/{fid}-image.png").convert("L")).astype(int)
    off=b[2]-900; out=[]
    for ra,rb in rows:
        lab=g[b[0]+ra-12:b[0]+rb+4, 864+off:906+off]<200
        ys=np.where(lab.any(axis=1))[0]; grp=[]
        for y in ys:
            if grp and y-grp[-1][-1]<=3: grp[-1].append(y)
            else: grp.append([y])
        two=[]
        for gg in [x for x in grp if len(x)>=6]:
            cols=lab[gg[0]:gg[-1]+1].any(axis=0); gl=[]; s=None
            for i,c in enumerate(list(cols)+[False]):
                if c and s is None: s=i
                if not c and s is not None: gl.append(i-s); s=None
            if len(gl)>=2: two.append(gl)
        out.append(10 if not two or two[-1][0]<0.7*two[-1][1] else 20)
    return out
def read(fid, first):
    a,m=masks(fid); b=bounds(m); read_ik2.BOUNDS=b
    res,rows,cols=read_ik2.analyse(fid,first); st=steps_for(fid,rows,b); out={}
    sps={}
    for k,v in res.items():
        if v and v.get("spacing"): sps.setdefault((date.fromisoformat(k)-first).days//7,[]).append(v["spacing"])
    for k,v in res.items():
        if not v: continue
        ri=(date.fromisoformat(k)-first).days//7
        if v.get("calm"): v["mph"]=[0.0]*48; v["filled"]="calm"
        elif not v["mph"] and v.get("tops") and sps.get(ri):
            sp=float(np.median(sps[ri])); v["mph"]=[round(t/sp*10,1) for t in v["tops"]]; v["filled"]="row_spacing"
        if not v["mph"]: continue
        ri=(date.fromisoformat(k)-first).days//7
        v["mph"]=[round(x*st[ri]/10,1) for x in v["mph"]]
        for key in ("gust","lull"):
            if v.get(key): v[key]=[None if x is None else round(x*st[ri]/10,1) for x in v[key]]
        out[k]=v
    return out,b,len(rows),len(cols),st
