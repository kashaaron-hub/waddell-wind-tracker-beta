"""Will it still turn on today? One model for every half hour from 12:30 to 18:30.

Target: at least one more rideable hour (two half-hours at 16.7 mph or more) between now and 19:30.
Compared with what the page does after 12:30: the station rules' live status, which reads "not enough wind"
as red whether or not wind is coming. Seasons held out, cutoffs nested, per clock time.

    python training/later.py            # inputs compared
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "windows"), os.path.join(HERE, "..", "backend")]
from build_windows import now_live_columns  # noqa: E402
from input_value_map import ll  # noqa: E402
from scoreboard import BAND, NOT_LIVE, PARAMS, base_features  # noqa: E402
from wx_groups import extra_frame, fcst13, load  # noqa: E402
from waddell import models as M  # noqa: E402

RIDE, HOURS = 16.7, np.arange(12.5, 18.51, 0.5)
P = dict(PARAMS, min_samples_leaf=25 * 6)        # 13 rows a day, strongly alike, so a leaf needs several days


def running(F):
    F = F.sort_values(["date", "h"]).reset_index(drop=True).copy()
    for s in ("46042", "46026", "KHAF"):
        g = F.groupby("date")[f"{s}_nw"]
        F[f"{s}_nwmax"] = g.cummax()
        c = F[f"{s}_nw"].notna().groupby(F.date).cumsum()
        F[f"{s}_nwmean"] = F[f"{s}_nw"].fillna(0).groupby(F.date).cumsum() / c.where(c > 0)
    return F


def table(ml="/tmp/ml", dat="/tmp/dat"):
    F = running(pd.read_pickle(f"{ml}/F.pkl")); F["date"] = F.date.astype(str)
    F["ride"] = (F.truth >= RIDE).astype(int)
    F["left"] = F.groupby("date").ride.transform("sum") - F.groupby("date").ride.cumsum()
    F["last"] = F.groupby("date").h.transform("max")
    F["later"] = (F.left >= 2).astype(int)
    d9 = pd.read_pickle(f"{ml}/f9_live.pkl"); d9 = d9[pd.to_datetime(d9.date).dt.month.between(4, 9)].copy(); d9["date"] = d9.date.astype(str)
    day = base_features(d9, exclude=NOT_LIVE + BAND)
    nine = load(dat, "_hrrr_x", "run9")
    f0 = fcst13(nine).merge(extra_frame(nine, "mx_"), on="date"); f0.columns = ["date"] + ["r9_" + c for c in f0.columns[1:]]
    now = [c for c in now_live_columns() if c[4:] in F]
    F = F.rename(columns={f"46012_{k}": f"f12_{k}" for k in ("spd", "nw", "x")})      # the 9am table has its own 46012
    F = F.rename(columns={c[4:]: c for c in now})
    F = F[["date", "h", "year", "truth", "left", "last", "later", "f12_spd", "f12_nw", "f12_x"] + now]
    t = F[F.h.isin(HOURS) & (F["last"] >= 19)].merge(d9[["date", "good"] + day], on="date").merge(f0, on="date", how="left").reset_index(drop=True)
    return t, now + ["h"], day, [c for c in f0 if c != "date"]


def rules(t):
    """(status, estimated mph) the page shows from 12:30, from the same readings."""
    ang = lambda nw, x: None if pd.isna(nw) or pd.isna(x) else float((315 + np.degrees(np.arctan2(x, nw))) % 360)
    out = []
    from datetime import datetime
    g = {c: t[c].values for c in t.columns if c.startswith("now_")}
    for i in range(len(t)):
        ob = lambda p: {"speed_kt": None if pd.isna(g[p + "_spd"][i]) else float(g[p + "_spd"][i]), "direction_deg": ang(g[p + "_nw"][i], g[p + "_x"][i])}
        b12 = {"speed_kt": None if pd.isna(t["f12_spd"].values[i]) else float(t["f12_spd"].values[i]), "direction_deg": ang(t["f12_nw"].values[i], t["f12_x"].values[i])}
        b42, hm = ob("now_46042"), ob("now_KHAF"); h = t.h.values[i]
        south = lambda o: M.in_sector(o["direction_deg"], 130, 220) and (o["speed_kt"] or 0) >= 4
        e = M.bluff_estimate(b12, b42, hm, datetime(2026, 7, 1, int(h), int(h % 1 * 60)))
        mph = np.nan if e is None else e["mph"]
        out.append(("red" if south(b42) else "orange" if south(hm) else "green" if mph >= M.GO_MPH else "orange" if mph >= M.GO_MPH - 3 else "red", mph))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def cut(p, y, miss=.06, green=.94):
    red = np.quantile(p[y == 1], miss)
    g = next((c for c in np.arange(.5, .995, .01) if (p >= c).sum() >= 30 and y[p >= c].mean() >= green), .995)
    return red, g


def heldout(t, cols, params=P, quiet=None, inner=None):
    """quiet: rows where the page is not already showing live wind. Cutoffs are set on those, because that is
    the only time this call is read."""
    quiet = np.ones(len(t), bool) if quiet is None else quiet
    y, yr = t.later.values, t.year.values; p = np.zeros(len(t)); st = np.empty(len(t), object); X = t[cols].values.astype(float)
    band = np.digitize(t.h, [14, 16])                           # cutoffs per part of the afternoon
    for k in np.unique(yr):
        tr = yr != k; p[~tr] = H(**params).fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1]
        q = np.full(len(t), np.nan)
        for j in np.unique(yr[tr]):
            a = tr & (yr != j); b = yr == j; q[b] = H(**params).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        for b in range(3):
            r, g = cut(q[tr & quiet & (band == b)], y[tr & quiet & (band == b)]); m = ~tr & (band == b)
            st[m] = np.where(p[m] < r, "red", np.where(p[m] >= g, "green", "orange"))
    return p, st


def show(lab, st, y, h, p=None):
    s = lambda m: f"miss {100*(st[m&(y==1)]=='red').mean():4.1f} green right {100*y[m&(st=='green')].mean() if (m&(st=='green')).any() else float('nan'):5.1f} decided {100*(st[m]!='orange').mean():4.1f}"
    print(f"{lab:34s} {s(np.ones(len(y),bool))}" + ("" if p is None else f" ll {ll(p,y).mean():.4f}"), flush=True)
    for a, b in ((12.5, 13.5), (14, 15.5), (16, 18.5)): print(f"    {a:4.1f}-{b:4.1f}  {s((h>=a)&(h<=b))}  still on later {100*y[(h>=a)&(h<=b)].mean():.0f}%", flush=True)


if __name__ == "__main__":
    t, now, day, r9 = table(); y, h = t.later.values, t.h.values
    print(len(t), "rows", t.date.nunique(), "days | now", len(now), "9am", len(day), "9am-run forecast", len(r9), flush=True)
    rs, est = rules(t); show("station rules (page today)", rs, y, h)
    q = est < M.GO_MPH
    q |= np.isnan(est)
    if "inputs" in sys.argv:
        for lab, c in (("live stations only", now), ("live + 9am inputs", now + day), ("live + 9am inputs + 9am-run", now + day + r9),
                       ("live + 9am-run only", now + r9 + ["doy"])):
            p, st = heldout(t, c, quiet=q); show(lab + ", not blowing", st[q], y[q], h[q], p[q])
        sys.exit()
    show("rules, not blowing", rs[q], y[q], h[q])
    for lab, par in (("chosen", P), ("leaf 25", dict(P, min_samples_leaf=25)), ("leaf 400", dict(P, min_samples_leaf=400))):
        p, st = heldout(t, now + day, par, quiet=q); show(f"live + 9am inputs, {lab}", st[q], y[q], h[q], p[q])
        if lab == "chosen": P0, S0 = p, st
    yr = t.year.values
    for k in np.unique(yr):
        m = q & (yr == k); print(k, f"rules miss {100*(rs[m&(y==1)]=='red').mean():.0f} -> {100*(S0[m&(y==1)]=='red').mean():.1f}  greens right {100*y[m&(S0=='green')].mean():.1f} (n {int((m&(S0=='green')).sum())})  decided {100*(S0[m]!='orange').mean():.0f}")
    # what a rider sees through the day: live green when blowing, else this call
    page = np.where(q, S0, "live"); old = np.where(q, rs, "live")
    for lab, v in (("rules", old), ("new", page)):
        d = pd.DataFrame({"d": t.date, "h": h, "v": v}).sort_values(["d", "h"]); d["pv"] = d.groupby("d").v.shift()
        f = d[d.pv.notna()]; print(lab, "changes per day", round((f.v != f.pv).sum() / t.date.nunique(), 2), "| red then green or live later that day:",
            round(100 * d.groupby("d").v.apply(lambda s: (lambda a: any(a[i] == "red" and any(b in ("green", "live") for b in a[i+1:]) for i in range(len(a))))(list(s))).mean(), 1), "% of days")
    t.assign(p=P0, status=S0, rules=rs, est=est)[["date", "h", "later", "p", "status", "rules", "est", "truth"]].to_pickle("/tmp/ml/later_oof.pkl")
