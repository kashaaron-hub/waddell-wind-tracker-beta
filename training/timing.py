"""When will it start, if it comes? A readout beside the 9:15 call, never the call itself.

Start = first of two half-hours in a row at 16.7 mph (from 10am). Days with a start only: the words are "if it comes".
Baseline = what a rider knows for free: the month's own past start times. Seasons held out.
    python training/timing.py"""
from residual_test import *  # noqa
from sklearn.linear_model import RidgeCV


def starts():
    F = pd.read_pickle("/tmp/ml/F.pkl").sort_values(["date", "h"]); F["date"] = F.date.astype(str); out = {}
    for d, g in F.groupby("date"):
        k, h = (g.truth >= 16.7).values, g.h.values
        i = np.where(k[:-1] & k[1:] & (np.diff(h) == .5))[0]; out[d] = h[i[0]] if len(i) else np.nan
    return pd.Series(out)


def hourly():
    """The forecast's own clock: northwest wind at the beach and offshore for each hour 1-7pm, from the 7am run."""
    r = pd.concat([load(DAT, "lag2_hrrr_x", "run9"), load(DAT, "lag2_hrrr_x_late", "late")]); r["date"] = r.date.astype(str)
    r["nw"] = -(r.u_kt * np.sin(np.radians(315)) + r.v_kt * np.cos(np.radians(315))); r = r[r.point.isin(["waddell", "waddell_off"])]
    p = r.pivot_table(index="date", columns=["point", "valid_pt"], values="nw"); p.columns = [f"hr_{a}_{b[:2]}" for a, b in p.columns]; return p


def held(X, y, yr, mk):
    o = np.zeros(len(y))
    for k in np.unique(yr): a = yr != k; o[~a] = mk().fit(X[a], y[a]).predict(X[~a])
    return o


if __name__ == "__main__":
    from sklearn.ensemble import HistGradientBoostingRegressor as R, ExtraTreesRegressor as ET
    t, C, *_ = table(); s = starts().reindex(t.date).values; st = pd.read_pickle("/tmp/ml/hybrid_status.pkl"); st = st.assign(date=st.date.astype(str)).set_index("date").status.reindex(t.date).values
    H = hourly().reindex(t.date); m = np.isfinite(s); y, yr, mo = s[m], t.year.values[m], pd.to_datetime(t.date).dt.month.values[m]; stm = st[m]; good = t.good.values[m] == 1
    print(len(y), "days with a start; median", np.median(y)); base = np.zeros(len(y))
    for i in range(len(y)): base[i] = np.median(y[(yr != yr[i]) & (mo == mo[i])])
    gbm = lambda: R(loss="absolute_error", max_depth=3, learning_rate=.05, max_iter=200, min_samples_leaf=20, l2_regularization=20.)
    f = lambda: make_pipeline(SimpleImputer(strategy="median"), ET(400, min_samples_leaf=3, max_features=.3, n_jobs=2, random_state=0))
    XC, XH = t[C].values.astype(float)[m], H.values.astype(float)[m]
    P = {"month only": base, "gb, live inputs": held(XC, y, yr, gbm), "forest, live inputs": held(XC, y, yr, f), "gb + hourly": held(np.hstack([XC, XH]), y, yr, gbm), "forest + hourly": held(np.hstack([XC, XH]), y, yr, f), "hourly alone, forest": held(XH, y, yr, f)}
    P["gb+forest, live"] = (P["gb, live inputs"] + P["forest, live inputs"]) / 2; P["gb+forest, hourly"] = (P["gb + hourly"] + P["forest + hourly"]) / 2
    late = y >= 15
    for n, p in P.items():
        e = np.abs(p - y); g = lambda k: f"{np.mean(e[k]):.2f}h"
        print(f"{n:22s} avg error {g(slice(None))} | green days {g(stm=='green')} yellow {g(stm=='orange')} red {g(stm=='red')} | after-3pm AUC all {roc_auc_score(late, p):.3f} not-green {roc_auc_score(late[stm!='green'], p[stm!='green']):.3f} | per yr " + " ".join(f"{e[yr==k].mean():.2f}" for k in np.unique(yr)), flush=True)
    pickle.dump((t.date.values[m], y, yr, mo, stm, P), open("/tmp/ml/timing.pkl", "wb"))
