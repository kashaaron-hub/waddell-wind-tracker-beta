import json, numpy as np, pandas as pd, glob
from zoneinfo import ZoneInfo
D="/home/claude/dat"; PT=ZoneInfo("America/Los_Angeles")
# realistic delivery delay per source (data used must be at least this old)
LAG={"buoy":35,"asos":15,"coops":10}
def asos(st):
    fs=sorted(glob.glob(f"{D}/*_{st}.csv")); x=pd.concat([pd.read_csv(f) for f in fs])
    x["t"]=pd.to_datetime(x["valid"]).dt.tz_localize("UTC")
    for c in ["sknt","drct","gust","mslp","tmpf","dwpf"]: x[c]=pd.to_numeric(x[c],errors="coerce")
    return x.rename(columns={"sknt":"spd","drct":"dir"}).sort_values("t").drop_duplicates("t").set_index("t")
def buoy(b):
    fs=sorted(glob.glob(f"{D}/*_{b}.csv")); x=pd.concat([pd.read_csv(f) for f in fs])
    x["t"]=pd.to_datetime(x["observed_at"],utc=True)
    x=x.rename(columns={"speed_kt":"spd","direction_deg":"dir","gust_kt":"gust"})
    for c in ["spd","dir","gust"]: x[c]=pd.to_numeric(x[c],errors="coerce")
    return x.sort_values("t").drop_duplicates("t").set_index("t")
def coops(s):
    fs=sorted(glob.glob(f"{D}/*_coops_{s}_wind.csv")); x=pd.concat([pd.read_csv(f,skipinitialspace=True) for f in fs])
    x.columns=[c.strip() for c in x.columns]
    x["t"]=pd.to_datetime(x["Date Time"]).dt.tz_localize("UTC")
    x=x.rename(columns={"Speed":"spd","Gust":"gust"}); x["dir"]=pd.to_numeric(x.iloc[:,2],errors="coerce")
    for c in ["spd","gust"]: x[c]=pd.to_numeric(x[c],errors="coerce")
    return x[["t","spd","dir","gust"]].sort_values("t").drop_duplicates("t").set_index("t")
S={}
for b in ["46012","46042","46026"]: S[b]=("buoy",buoy(b))
for st in ["KHAF","KSFO","KMRY","KWVI","KSQL","KPAO","KOAK","KSJC","KSAC","KACV","KLVK"]: S[st]=("asos",asos(st))
S["SF"]=("coops",coops("9414290"))
print({k:len(v[1]) for k,v in S.items()})
# truth grid: every 30 min 10:00–19:30 PT, Apr–Sep
A=json.load(open("/home/claude/truthbr/ikitesurf_bluff_2021_2025.json")); A.update(json.load(open("/home/claude/truthbr/ikitesurf_bluff_2026.json")))
rows=[]
for k,v in A.items():
    if not v or not v.get("mph") or not (4<=int(k[5:7])<=9): continue
    m=np.array([np.nan if x is None else x for x in v["mph"]],float); n=len(m); hr=np.arange(n)/n*v.get("span_h",24.0)
    def arr(key):
        a=v.get(key)
        return np.array([np.nan if x is None else x for x in a],float) if a and len(a)==n else np.full(n,np.nan)
    gu,lu=arr("gust"),arr("lull")
    for h in np.arange(10,19.51,0.5):
        sel=(hr>=h-0.25)&(hr<h+0.25)
        if sel.sum()<2: continue
        tv=np.nanmean(m[sel])
        if not np.isfinite(tv): continue
        tp=pd.Timestamp(f"{k} {int(h):02d}:{int(round(h%1*60)):02d}").tz_localize(PT).tz_convert("UTC")
        with np.errstate(all="ignore"):
            g_,l_=np.nanmax(gu[sel]) if np.isfinite(gu[sel]).any() else np.nan, np.nanmin(lu[sel]) if np.isfinite(lu[sel]).any() else np.nan
        rows.append((k,h,tp,tv,g_,l_))
G=pd.DataFrame(rows,columns=["date","h","t","truth","truth_gust","truth_lull"]).sort_values("t").reset_index(drop=True)
G["truth_spread"]=G.truth_gust-G.truth_lull
def nwc(spd,d): return spd*np.cos(np.radians(d-315))
def crs(spd,d): return spd*np.sin(np.radians(d-315))
F=G.copy()
for name,(kind,x) in S.items():
    x=x.dropna(subset=["spd"])          # match live: use the latest report that has wind
    lag=pd.Timedelta(minutes=LAG[kind])
    for back,suf in [(0,""),(30,"_m30"),(60,"_m60")]:
        q=pd.DataFrame({"tq":G.t-lag-pd.Timedelta(minutes=back)}).sort_values("tq")
        j=pd.merge_asof(q,x.reset_index().rename(columns={"t":"tq"}),on="tq",direction="backward",tolerance=pd.Timedelta(minutes=70)).sort_index()
        j=j.reindex(q.index).sort_index()
        if back==0:
            F[f"{name}_spd"]=j.spd.values; F[f"{name}_nw"]=nwc(j.spd,j.dir).values; F[f"{name}_x"]=crs(j.spd,j.dir).values
            if "gust" in j: F[f"{name}_gsp"]=(j.gust-j.spd).values
            if kind=="asos":
                F[f"{name}_p"]=j.mslp.values; F[f"{name}_t"]=j.tmpf.values
        elif name in ("46042","46012","KHAF","SF","46026"):
            F[f"{name}_nw{suf}"]=nwc(j.spd,j.dir).values
for name in ("46042","46012","KHAF","SF","46026"):
    F[f"{name}_tr30"]=F[f"{name}_nw"]-F[f"{name}_nw_m30"]; F[f"{name}_tr60"]=F[f"{name}_nw"]-F[f"{name}_nw_m60"]
F["dp_sfo_sac"]=F.KSFO_p-F.KSAC_p; F["dp_acv_sfo"]=F.KACV_p-F.KSFO_p
F["heat_sac"]=F.KSAC_t-F.KHAF_t; F["heat_sjc"]=F.KSJC_t-F.KHAF_t; F["heat_lvk"]=F.KLVK_t-F.KHAF_t
F["doy"]=pd.to_datetime(F.date).dt.dayofyear; F["year"]=F.date.str[:4].astype(int)
F.to_pickle("/home/claude/truthbr/training_tables/F.pkl"); print(F.shape, F.year.value_counts().sort_index().to_dict())
print(F.filter(like="_spd").notna().mean().round(2).to_dict())
