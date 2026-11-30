import sys, glob, json, math, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/waddell-wind-tracker-beta/backend")
from datetime import datetime, timedelta, date, timezone
from zoneinfo import ZoneInfo
from waddell import engine as E
PT = ZoneInfo("America/Los_Angeles"); D = "/tmp/wd2"
def cat(suffix):
    fs = sorted(glob.glob(f"{D}/*_{suffix}.csv")); return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
asos = {}
for st in ["HAF","SFO","SAC","MRY","WVI","OAK","PAO","SQL"]:
    a = cat("K"+st)
    if a.empty: continue
    a["t"] = pd.to_datetime(a["valid"]).dt.tz_localize("UTC")   # IEM valid is UTC
    for c in ["sknt","drct","gust","mslp","tmpf","dwpf"]: a[c] = pd.to_numeric(a[c], errors="coerce")
    asos[st] = a.sort_values("t").drop_duplicates("t").set_index("t")
buoys = {}
for b in ["46012","46026","46042"]:
    x = cat(b)
    if x.empty: continue
    x["t"] = pd.to_datetime(x["observed_at"], utc=True)
    buoys[b] = x.sort_values("t").drop_duplicates("t").set_index("t")
H = cat("hrrr"); H = H.drop_duplicates(["date","kind","valid_pt","point"])
W = json.load(open("/tmp/ik/ik_winter.json"))

def vmean(dirs, w=None):
    dirs = np.asarray(dirs, float); ok = np.isfinite(dirs)
    if not ok.any(): return None
    r = np.radians(dirs[ok]); w = np.ones(ok.sum()) if w is None else np.asarray(w, float)[ok]
    return round(math.degrees(math.atan2((w*np.sin(r)).sum(), (w*np.cos(r)).sum())) % 360)

def nws_at(st, t):
    a = asos.get(st)
    if a is None: return {}
    s = a.loc[:t].tail(12)
    if s.empty or (t - s.index[-1]) > pd.Timedelta(hours=2): return {}
    r = s.iloc[-1]; p = s["mslp"].dropna()
    old = a.loc[t - pd.Timedelta(hours=4): t - pd.Timedelta(hours=2), "mslp"].dropna()
    pc = round(p.iloc[-1] - old.iloc[0], 1) if len(p) and len(old) else None
    f = lambda v: None if pd.isna(v) else float(v)
    return {"pressure_mb": f(p.iloc[-1]) if len(p) else None, "temp_f": f(r.tmpf), "dewpoint_f": f(r.dwpf), "speed_kt": f(r.sknt),
            "direction_deg": None if pd.isna(r.drct) else int(r.drct), "gust_kt": f(r.gust), "observed_at": s.index[-1].isoformat(), "pressure_change_3h": pc}

def buoy_at(b, t):
    x = buoys.get(b)
    if x is None: return []
    s = x.loc[t - pd.Timedelta(hours=3): t].iloc[::-1]
    out = []
    for ts, r in s.iterrows():
        g = lambda c: None if pd.isna(r[c]) else float(r[c])
        out.append({"observed_at": ts.isoformat(), "speed_kt": g("speed_kt"), "gust_kt": g("gust_kt"),
                    "direction_deg": None if pd.isna(r["direction_deg"]) else int(r["direction_deg"]), "wave_ft": g("wave_ft"), "period_s": g("period_s")})
    return out

def raw_at(t, fc=None):
    return {"nws": {"K"+st: nws_at(st, t) for st in asos}, "buoy": buoy_at("46012", t), "buoy_46042": buoy_at("46042", t),
            "buoy_46026": buoy_at("46026", t), "waves": {}, "synoptic": {}, "ridge_fallback": None, "forecast": fc or {},
            "sounding": None, "tides": [], "fog_now": None}

def hrrr_fc(d):
    h = H[(H.date == d.isoformat()) & (H.kind == "eve") & (H.point == "waddell")]
    if h.empty: return None
    return {"date": d.isoformat(), "model": "HRRR 00Z", "hours": [{"hour": int(r.valid_pt[:2]), "wind_kt": float(r.spd_kt), "gust_kt": None,
            "direction_deg": int(r.dir_deg)} for r in h.itertuples()]}

def label(d):
    v = W.get(d.isoformat())
    if v is None: return None
    if v.get("manual"): good = v["good"]
    else:
        m = np.array(v["mph"]); n = len(m); hr = np.arange(n) * 24 / n; s = (hr >= 10) & (hr < 19)
        good = (m[s] >= 16.7).sum() * 24 / n >= 2
    t0 = datetime(d.year, d.month, d.day, 12, tzinfo=PT).astimezone(timezone.utc); t1 = t0 + timedelta(hours=5)
    src = []
    h = H[(H.date == d.isoformat()) & (H.kind == "run9") & (H.point == "waddell")]
    if len(h): src.append(vmean(h.dir_deg, h.spd_kt))
    a = asos.get("HAF")
    if a is not None:
        s = a.loc[t0:t1]; s = s[s.sknt >= 5]
        if len(s) >= 3: src.append(vmean(s.drct, s.sknt))
    spreads = []
    for b in ["46026", "46012"]:
        x = buoys.get(b)
        if x is None: continue
        s = x.loc[t0:t1]
        if len(s) >= 3:
            src.append(vmean(s.direction_deg, s.speed_kt)); spreads.append(float((s.gust_kt - s.speed_kt).mean()))
    src = [x for x in src if x is not None]
    dirn = vmean(src) if src else None
    spread_ = np.nanmean(spreads) if spreads else None
    agree = None if len(src) < 2 else max(min(abs(a - b), 360 - abs(a - b)) for a in src for b in src)
    nw = dirn is not None and 285 <= dirn <= 325
    sw = dirn is not None and 200 <= dirn <= 240
    gust_ok = spread_ is None or spread_ <= 9
    return {"date": d.isoformat(), "speed_good": bool(good), "dir": dirn, "n_src": len(src), "spread_deg": agree,
            "gust_spread": None if spread_ is None else round(spread_, 1), "good": bool(good and nw and gust_ok),
            "sw_windy": bool(good and sw)}

rows = []
for k in sorted(W):
    d = date.fromisoformat(k)
    if d.month not in (9, 10, 11, 12, 1, 2): continue
    if not len(H[H.date == k]): continue
    L = label(d)
    if not L: continue
    for hh in (9, 11):
        t = datetime(d.year, d.month, d.day, hh, tzinfo=PT).astimezone(timezone.utc)
        st = E.build_status(t, raw_at(pd.Timestamp(t)))
        # force winter set regardless of date (Sep is "season" by the date switch)
        ms = st["models"] if st["mode"] == "winter" else st["models_alt"]
        L[f"wfm1_{hh}"] = ms["WWF-WFM-1"]["status"]; L[f"wfm2_{hh}"] = ms["WWF-WFM-2"]["status"]
        L[f"wfm2_{hh}_head"] = ms["WWF-WFM-2"]["headline"]
    te = datetime.combine(d - timedelta(days=1), datetime.min.time()).replace(hour=19, tzinfo=PT).astimezone(timezone.utc)
    st = E.build_status(te, raw_at(pd.Timestamp(te), hrrr_fc(d)))
    ms = st["models"] if st["mode"] == "winter" else st["models_alt"]
    L["ndf"] = ms["WWF-NDF-1"]["status"]; L["ndf_head"] = ms["WWF-NDF-1"]["headline"]
    rows.append(L)
df = pd.DataFrame(rows); df.to_csv("/tmp/wbt/winter_bt.csv", index=False)
print(len(df), "days")
