"""Three rider notes about winter south wind (pasted by the user 2026-12-23), checked on past south days.
Nobody has recorded which days were rideable, so this tests the wind, rain and swell parts only."""
import warnings; warnings.filterwarnings("ignore")
import winter_south as WS, json
from winter import *  # noqa
E, R, cols, w, sd, y, _ = WS.tables(); S = E[["date"]].assign(dir=sd)[y == 1].set_index("date"); J = json.load(open("/tmp/tr2/ikitesurf_bluff_winter_2021_2026.json"))
def obs(tag, sid):
    try: x = pd.read_csv(f"/tmp/dat/{tag}_{sid}.csv")
    except Exception: return pd.DataFrame()
    if "valid" in x: d = pd.DataFrame({"t": pd.to_datetime(x.valid, errors="coerce", utc=True), "spd": pd.to_numeric(x.sknt, errors="coerce"), "gust": pd.to_numeric(x.gust, errors="coerce"), "deg": pd.to_numeric(x.drct, errors="coerce")})
    elif "observed_at" in x: d = pd.DataFrame({"t": pd.to_datetime(x.observed_at, errors="coerce", utc=True, format="mixed"), "spd": x.speed_kt, "gust": x.gust_kt, "deg": x.direction_deg, "wave": x.wave_ft})
    else: return pd.DataFrame()
    t = d.t.dt.tz_convert("America/Los_Angeles"); return d.assign(date=t.dt.strftime("%Y-%m-%d"), h=t.dt.hour + t.dt.minute / 60)
O = {s: pd.concat([obs(t, s) for t in TAGS]) for s in ("KHAF", "46012", "46026")}
X = pd.concat([pd.read_csv(f"/tmp/dat/{t}_hrrr_x.csv") for t in TAGS]); X = X[(X.kind == "run9") & (X.point == "waddell")].copy(); X["h"] = X.valid_pt.str[:2].astype(int)
rows = []
for d in S.index:
    m = np.array((J.get(d) or {}).get("mph") or [], float); r = {"date": d, "dir": S.dir[d]}
    if len(m):
        h = np.arange(len(m)) * 24 / len(m); k = (h >= 10) & (h < 19); v = m[k & (m >= 16.7)]; r.update(hours=(m[k] >= 16.7).sum() * 24 / len(m), peak=m[k].max(), wobble=np.abs(np.diff(m[k])).mean() / max(m[k].mean(), 1), dips=((m[k][1:] < 12) & (m[k][:-1] >= 16.7)).sum())
    for s in ("46012", "46026"):
        q = O[s]; q = q[(q.date == d) & q.h.between(10, 19) & (q.spd >= 10)]
        if len(q) >= 3 and "gustf" not in r: r["gustf"] = (q.gust / q.spd).median()
        q = O[s]; q = q[(q.date == d) & q.h.between(10, 19)]
        if "wave" not in r and q.wave.notna().any(): r["wave"] = q.wave.median()
    q = X[X.date == d]; r["rainh"] = int((q.prate_mmhr >= .25).sum()) if len(q) == 4 else np.nan; r["hg"] = (q.gust_kt / q.spd_kt).median() if len(q) else np.nan
    rows.append(r)
D = pd.DataFrame(rows); D["angle"] = pd.cut(D.dir, [0, 150, 170, 215, 241], labels=["<150 SE", "150-170 SSE", "170-215 S-SSW", "215+ SW"])
print(D.groupby("angle")[["hours", "peak", "wobble", "dips", "gustf", "hg", "wave", "rainh"]].median().round(2).assign(n=D.groupby("angle").size()))
from scipy.stats import spearmanr
for c in ("gustf", "hg", "wobble"): k = D[c].notna(); print(c, "vs direction: rho %.2f p %.2f n %d" % (*spearmanr(D.dir[k], D[c][k]), k.sum()))
print("forecast rain in 1-4pm hours:", D.rainh.value_counts(dropna=False).sort_index().to_dict(), "| buoy waves", D.wave.describe().round(1).to_dict()); print("under 10 ft", (D.wave < 10).sum(), "of", D.wave.notna().sum(), "| 170+ , under 10 ft and 2+ dry hours of 4:", ((D.dir >= 170) & (D.wave < 10) & (D.rainh <= 2)).sum())
# dry window: hour by hour rain on south days needs more than 4 hours of forecast; Bluff wind before and after the front turns (Half Moon Bay swings west)
z = O["KHAF"]; G = []
for d in S.index:
    q = z[(z.date == d) & (z.spd >= 4) & z.h.between(10, 21)].sort_values("h"); f = q[(q.deg > 240) & (q.deg < 340)]
    if len(q) and len(f): G.append(f.h.iloc[0])
print("days the wind swung west to northwest between 10am and 9pm at Half Moon Bay:", len(G), "of", len(S), "median hour", np.median(G) if G else None)
json.dump({"wave_days": int(D.wave.notna().sum()), "wave_10": int((D.wave >= 10).sum()), "swing": len(G), "swing_h": float(np.median(G))}, open("/tmp/ml/south_extra.json", "w"))      # read by train_timing.py
