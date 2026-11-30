import json, numpy as np, pandas as pd
A=json.load(open("/tmp/truthbr/ikitesurf_bluff_2021_2025.json")); A.update(json.load(open("/tmp/truthbr/ikitesurf_bluff_2026.json")))
TH=[(16.7,"light"),(19,"normal"),(25,"nuking")]
def cat(v):
    if v is None or not np.isfinite(v): return None
    c="none"
    for t,n in TH:
        if v>=t: c=n
    return c
WIN={"midday":(12,14),"afternoon":(14,17),"evening":(17,19.5)}
CALLS={"morning":10.5,"midday":12.5,"afternoon":15,"evening":17}
grid=np.arange(8,21,0.25); recs=[]
for k,v in A.items():
    if not v or not v.get("mph") or not (4<=int(k[5:7])<=9): continue
    m=np.array([np.nan if x is None else x for x in v["mph"]],float); n=len(m); hr=np.arange(n)/n*v.get("span_h",24.0)
    s=pd.Series(np.interp(grid,hr,m,left=np.nan,right=np.nan)).rolling(3,center=True,min_periods=2).median().values
    if np.isnan(s[(grid>=10)&(grid<19.5)]).mean()>0.2: continue
    for call,h in CALLS.items():
        now=cat(s[np.argmin(abs(grid-h))])
        if now is None: continue
        good=np.nansum((s>=16.7)&(grid>=10)&(grid<19))*0.25>=2
        if now=="none": now="none_good" if good else "none_bad"
        for w,(a,b) in WIN.items():
            if b<=h: continue
            sel=(grid>=max(a,h))&(grid<b); wc=cat(np.nanmedian(s[sel]))
            if wc: recs.append((call,now,w,wc))
df=pd.DataFrame(recs,columns=["call","now","win","cat"])
out={}
for (c,nw,w),g in df.groupby(["call","now","win"]):
    vc=g.cat.value_counts(); out.setdefault(c,{}).setdefault(nw,{})[w]={"n":int(len(g)),**{k:round(float(vc.get(k,0))/len(g),2) for k in ["none","light","normal","nuking"]}}
json.dump(out,open("/home/claude/waddell-wind-tracker-beta/backend/waddell/zone_transitions.json","w"),indent=1)
for c in CALLS:
    for nw in ["none_good","none_bad","light","normal","nuking"]:
        r=out.get(c,{}).get(nw,{})
        print(c,nw," | ".join(f"{w}: n{v['n']} " + "/".join(f"{int(v[k]*100)}" for k in ["none","light","normal","nuking"]) for w,v in r.items()))
