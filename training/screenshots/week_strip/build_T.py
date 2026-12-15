import json, numpy as np, pandas as pd
A=json.load(open("/home/claude/truthbr/ikitesurf_bluff_2021_2025.json")); A.update(json.load(open("/home/claude/truthbr/ikitesurf_bluff_2026.json")))
WIN={"midday":(12,14),"afternoon":(14,17),"evening":(17,19.5)}
def zi(v): return np.nan if not np.isfinite(v) else (0 if v<16.7 else 1 if v<19 else 2 if v<25 else 3)
grid=np.arange(8,21,0.25); rows=[]
for k,v in A.items():
    if not v or not v.get("mph"): continue
    m=np.array([np.nan if x is None else x for x in v["mph"]],float); n=len(m); hr=np.arange(n)/n*v.get("span_h",24.0)
    s=pd.Series(np.interp(grid,hr,m,left=np.nan,right=np.nan)).rolling(3,center=True,min_periods=2).median().values
    r={"date":k}
    for w,(a,b) in WIN.items():
        sel=(grid>=a)&(grid<b); x=s[sel]
        if np.isnan(x).mean()>0.5: r[w]=np.nan; r[w+"_mph"]=np.nan; continue
        r[w+"_mph"]=float(np.nanmedian(x)); r[w]=zi(r[w+"_mph"])
        for key in ("gust","lull"):
            a=v.get(key)
            if a and len(a)==n:
                q=np.array([np.nan if z is None else z for z in a],float); qs=np.interp(grid,hr,np.where(np.isfinite(q),q,np.nan),left=np.nan,right=np.nan)[sel]
                r[w+"_"+key]=float(np.nanmax(qs) if key=="gust" else np.nanmin(qs)) if np.isfinite(qs).any() else np.nan
        if w+"_gust" in r and w+"_lull" in r: r[w+"_spread"]=r[w+"_gust"]-r[w+"_lull"]
    rows.append(r)
T=pd.DataFrame(rows); T.to_pickle("/home/claude/truthbr/training_tables/T.pkl")
print(len(T)); print({w:T[w].value_counts(normalize=True).sort_index().round(2).to_dict() for w in WIN})
