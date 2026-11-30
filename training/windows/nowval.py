import sys, json, numpy as np, pandas as pd
sys.path.insert(0,"/home/claude/waddell-wind-tracker-beta/backend")
from waddell import models as M
from datetime import datetime
from zoneinfo import ZoneInfo
PT=ZoneInfo("America/Los_Angeles")
A=json.load(open("/tmp/truthbr/ikitesurf_bluff_2021_2025.json")); A.update(json.load(open("/tmp/truthbr/ikitesurf_bluff_2026.json")))
def ld(y,n):
    try: x=pd.read_csv(f"/tmp/dat/{y}_{n}.csv")
    except Exception: return None
    if "valid" in x:
        x["t"]=pd.to_datetime(x["valid"]).dt.tz_localize("UTC"); x=x.rename(columns={"sknt":"speed_kt","drct":"direction_deg"})
    else: x["t"]=pd.to_datetime(x["observed_at"],utc=True)
    for c in ["speed_kt","direction_deg"]: x[c]=pd.to_numeric(x[c],errors="coerce")
    return x.dropna(subset=["speed_kt"]).sort_values("t").set_index("t")
def at(x,t,maxage=75):
    if x is None: return {}
    s=x.loc[:t].tail(1)
    if s.empty or (t-s.index[-1]).total_seconds()>maxage*60: return {}
    r=s.iloc[-1]; return {"speed_kt":float(r.speed_kt),"direction_deg":None if pd.isna(r.direction_deg) else int(r.direction_deg)}
TH=[(16.7,"light"),(19,"normal"),(25,"nuking")]
def zc(v):
    c="none"
    for t,n in TH:
        if v>=t: c=n
    return c
rows=[]
for y in range(2021,2027):
    b12,b42,haf=ld(y,"46012"),ld(y,"46042"),ld(y,"KHAF")
    for k,v in A.items():
        if not k.startswith(str(y)) or not v or not v.get("mph") or not (4<=int(k[5:7])<=9): continue
        m=np.array([np.nan if x is None else x for x in v["mph"]],float); n=len(m); hr=np.arange(n)/n*v.get("span_h",24.0)
        d=datetime.fromisoformat(k)
        for h in np.arange(11,19.01,0.5):
            sel=(hr>=h-0.25)&(hr<h+0.25); tv=np.nanmean(m[sel]) if sel.any() else np.nan
            if not np.isfinite(tv): continue
            tp=datetime(d.year,d.month,d.day,int(h),int((h%1)*60),tzinfo=PT); t=pd.Timestamp(tp).tz_convert("UTC")
            e=M.bluff_estimate(at(b12,t),at(b42,t),at(haf,t),tp)
            if e: rows.append((y,k,h,tv,e["mph"],e["sources"]))
df=pd.DataFrame(rows,columns=["y","date","h","truth","est","src"]); df.to_pickle("/tmp/bands/nowval.pkl")
df["err"]=df.est-df.truth
print(f"{len(df)} half-hours, {df.date.nunique()} days")
print("by year: n / typical error (median abs) / within ±3 mph / zone right")
for y,g in df.groupby("y"):
    print(y,len(g),"%.1f"%g.err.abs().median(),"%.0f%%"%(100*(g.err.abs()<=3).mean()),"%.0f%%"%(100*(g.truth.map(zc)==g.est.map(zc)).mean()))
r=df[df.truth>=14]
print("when Bluff ≥14 mph: typical error %.1f, within ±3 %.0f%%, zone right %.0f%%, bias %+.1f"%(r.err.abs().median(),100*(r.err.abs()<=3).mean(),100*(r.truth.map(zc)==r.est.map(zc)).mean(),r.err.median()))
print(pd.crosstab(df.truth.map(zc),df.est.map(zc),normalize="index").reindex(index=["none","light","normal","nuking"],columns=["none","light","normal","nuking"]).mul(100).round(0).to_string())
