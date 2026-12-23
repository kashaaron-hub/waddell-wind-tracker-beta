"""A trained winter model: tomorrow's (and today's) clearing-wind chance from the HRRR forecast.

Good winter day = the label in winter_labels_backtest_2021_2026.csv: 2 h at 16.7 mph AND wind from 285-325 AND
not too gusty. Whole winters held out (Sep-Feb), cutoffs nested. Compared with WWF-NDF-1's winter rule and with
WFM-2's 9am and 11am station rules on the same days.
    python training/winter.py
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend")]
from input_value_map import ll  # noqa: E402
from scoreboard import PARAMS  # noqa: E402
from waddell import ndf2 as ND  # noqa: E402

TAGS = ["2021fall", "2022jf", "2022fall", "2023jf", "2023fall", "2024jf", "2024fall", "2025jf", "2025fall", "2026jf", "2026fall"]
VT = ND.VTS


def winter_block(E):
    """NDF-2's block plus what winter needs: cross-shore wind (direction) and the pressure rise behind a front."""
    f = ND.eve_block(E)
    g = lambda vt, p, k: (E.get((vt, p)) or {}).get(k)
    for p in ("waddell", "waddell_off", "b46012", "b46026"):
        v = [g(vt, p, "spd_kt") * np.sin(np.radians(g(vt, p, "dir_deg") - 315)) for vt in VT if g(vt, p, "spd_kt") is not None and g(vt, p, "dir_deg") is not None]
        f[f"e_{p}_x_mean"] = float(np.mean(v)) if v else np.nan
    for p in ("waddell_off", "sfo", "sac"):
        a, b = g(VT[0], p, "mslp_mb"), g(VT[-1], p, "mslp_mb"); f[f"e_{p}_dp"] = b - a if a is not None and b is not None else np.nan
    return f


def blocks(kind, files):
    rows = []
    for fn in files:
        x = pd.read_csv(fn); x = x[x.kind == kind]
        for d, y in x.groupby("date"):
            E = {(r.valid_pt, r.point): {k: (None if pd.isna(getattr(r, k)) else float(getattr(r, k))) for k in ("spd_kt", "dir_deg", "mslp_mb", "t_f")} for r in y.itertuples()}
            rows.append({"date": d, **winter_block(E)})
    return pd.DataFrame(rows).drop_duplicates("date")


def lead(p, y, miss, green, floor=8):
    red = np.quantile(p[y == 1], miss)
    g = next((c for c in np.arange(.3, .99, .01) if (p >= c).sum() >= floor and y[p >= c].mean() >= green), .995)
    return red, g


def heldout(t, cols, extra=None, w=1.0, miss=.10, green=.75, params=PARAMS):
    """extra: summer days added to every training set with weight w."""
    y, W = t.good.values.astype(int), t.winter.values; p, st = np.zeros(len(t)), np.empty(len(t), object)
    X = t[cols].values.astype(float); XE = None if extra is None else extra[cols].values.astype(float)
    def fit(m):
        if extra is None: return H(**params).fit(X[m], y[m])
        return H(**params).fit(np.vstack([X[m], XE]), np.r_[y[m], extra.good.values.astype(int)], sample_weight=np.r_[np.ones(m.sum()), np.full(len(extra), w)])
    for k in np.unique(W):
        tr = W != k; p[~tr] = fit(tr).predict_proba(X[~tr])[:, 1]; q = np.full(len(t), np.nan)
        for j in np.unique(W[tr]): q[W == j] = fit(tr & (W != j)).predict_proba(X[W == j])[:, 1]
        a = tr & t.core.values; r, g = lead(q[a], y[a], miss, green); st[~tr] = np.where(p[~tr] < r, "red", np.where(p[~tr] >= g, "green", "orange"))
    return p, st


def show(lab, st, y, p=None, m=None):
    m = np.ones(len(y), bool) if m is None else m; st, y = st[m], y[m]; q = None if p is None else p[m]
    gr = st == "green"; yl = st == "orange"
    from sklearn.metrics import roc_auc_score
    print(f"{lab:36s} good called red {100*(st[y==1]=='red').mean():3.0f}% ({(st[y==1]=='red').sum()}/{y.sum()}) | green {gr.sum():3d} right {100*y[gr].mean() if gr.any() else float('nan'):3.0f}% | yellow {100*yl.mean():3.0f}% good {100*y[yl].mean() if yl.any() else float('nan'):3.0f}% | red {100*(st=='red').mean():3.0f}%"
          + ("" if p is None else f" | ll {ll(q, y).mean():.3f} auc {roc_auc_score(y, q):.3f}"), flush=True)


def data(kind="eve"):
    L = pd.read_csv("/tmp/tr2/winter_labels_backtest_2021_2026.csv"); d = pd.to_datetime(L.date)
    L["good"] = L.good.astype(int); L["winter"] = np.where(d.dt.month >= 9, d.dt.year, d.dt.year - 1); L["doy"] = d.dt.dayofyear
    from waddell import config as C
    L["core"] = [C.season(x.month, x.day) == "winter" for x in d]
    b = blocks(kind, [f"/tmp/dat/{t}_hrrr.csv" for t in TAGS]); t = L.merge(b, on="date").reset_index(drop=True)
    cols = [c for c in b.columns if c != "date"] + ["doy"]
    s = blocks(kind, [f"/tmp/dat/{y}_hrrr.csv" for y in range(2021, 2027)])
    e = pd.read_pickle("/tmp/ml/eve.pkl")[["date", "good", "doy"]]; e["date"] = e.date.astype(str); s = e.merge(s, on="date")
    return t, cols, s[pd.to_datetime(s.date).dt.month.between(4, 8)]


if __name__ == "__main__":
    for kind in ("eve", "run9"):
        t, cols, s = data(kind); y, c = t.good.values, t.core.values
        print(f"\n== {'evening run (next-day call)' if kind=='eve' else '9am run (call by about 10:45)'}: {len(t)} days, {int(c.sum())} in winter mode with {int(y[c].sum())} good; {len(cols)} inputs")
        if kind == "eve": show("NDF-1 winter rule", t.ndf.values, y, m=c)
        else: show("station rules 9am", t.wfm2_9.values, y, m=c); show("station rules 11am", t.wfm2_11.values, y, m=c)
        for lab, ex, w in (("trained, Sep-Feb only", None, 1), ("trained + summer days x1", s, 1.), ("trained + summer days x0.3", s, .3)):
            p, st = heldout(t, cols, ex, w); show(lab, st, y, p, c)
            if ex is None:
                for k in sorted(set(t.winter)): m = c & (t.winter.values == k); print("     ", k, "good", y[m].sum(), "missed", ((st == "red") & (y == 1) & m).sum(), "greens", ((st == "green") & m).sum(), "right", ((st == "green") & (y == 1) & m).sum())
