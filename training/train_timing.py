"""Train backend/waddell/timing.joblib: when the wind starts if it comes, which reds deserve a second look, and winter south wind.

Everything reported is held out: the start model, the width of the range, the second-look line and the south cutoffs all
come from the other seasons.      python training/train_timing.py"""
from timing import *  # noqa
import joblib, json, hybrid_calls_data as HC
from hybrid import base_calls
from waddell import hybrid as HY
from sklearn.ensemble import HistGradientBoostingRegressor as R
OUT = os.path.join(HERE, "..", "backend", "waddell", "timing.joblib"); BINS = [11.5, 14.0]; Q = (.15, .85); CATCH = .8
reg = lambda: R(loss="absolute_error", max_depth=3, learning_rate=.05, max_iter=200, min_samples_leaf=20, l2_regularization=20., random_state=0)
half = lambda lo, hi: (np.maximum(np.floor(lo * 2) / 2, 10), np.minimum(np.ceil(hi * 2) / 2, 19))


def spread(r, b): return [[float(np.quantile(r[b == j], q)) for q in Q] for j in range(len(BINS) + 1)]


def one(name, X, cols, date, y, yr, chance, status):
    X = HY.tidy(X); s = starts().reindex(date).values; k = np.isfinite(s); m = np.where(k)[0]; p = np.full(len(y), np.nan)
    for z in np.unique(yr): a = yr != z; p[~a] = reg().fit(X[a & k], s[a & k]).predict(X[~a])
    lo, hi = np.zeros(len(y)), np.zeros(len(y)); b = np.digitize(p, BINS); look = np.zeros(len(y), bool)
    for z in np.unique(yr):
        # the width comes from the other seasons' own held-out errors, re-made without season z
        a = yr != z; q = np.full(len(y), np.nan)
        for w in np.unique(yr[a]): u = a & (yr != w) & k; q[yr == w] = reg().fit(X[u], s[u]).predict(X[yr == w])
        S = spread((s - q)[a & k], np.digitize(q[a & k], BINS)); t = yr == z; lo[t], hi[t] = p[t] + np.array([S[j][0] for j in b[t]]), p[t] + np.array([S[j][1] for j in b[t]])
        miss = a & (status == "red") & (y == 1); look[t] = (status[t] == "red") & (chance[t] >= np.quantile(chance[miss], 1 - CATCH))
    lo, hi = half(lo, hi); mo = pd.to_datetime(date).month.values; base = np.array([np.median(s[k & (yr != yr[i]) & (mo == mo[i])]) for i in m])
    ok = (s >= lo) & (s <= hi); red = status == "red"; G = y == 1
    T = {"error_h": float(np.abs(p - s)[k].mean()), "month_error_h": float(np.abs(base - s[m]).mean()), "covered": float(ok[k].mean()), "covered_not_green": float(ok[k & (status != "green")].mean()),
         "look_days": int(look.sum()), "look_good": int((look & G).sum()), "red_days": int(red.sum()), "red_good": int((red & G).sum()), "look_some": int((look & k).sum())}
    print(f"{name}: error {T['error_h']:.2f}h (month alone {T['month_error_h']:.2f}) | range right {100*T['covered']:.0f}%, not-green days {100*T['covered_not_green']:.0f}%, width green {np.mean((hi-lo)[k&(status=='green')]):.1f}h other {np.mean((hi-lo)[k&(status!='green')]):.1f}h | second look: {T['look_days']} of {T['red_days']} reds, {T['look_good']} of {T['red_good']} missed goods, some wind on {T['look_some']} | rest {T['red_days']-T['look_days']} reds, {T['red_good']-T['look_good']} good")
    print("   per year look good/days", {int(z): f"{(look&G&(yr==z)).sum()}/{(look&(yr==z)).sum()} of {(red&G&(yr==z)).sum()}" for z in np.unique(yr)})
    f = reg().fit(X[k], s[k]); h = p[k]
    return {"model": f, "columns": list(cols), "bins": BINS, "spread": spread(s[k] - h, np.digitize(h, BINS)), "look": float(np.quantile(chance[red & G], 1 - CATCH)), "test": T}


if __name__ == "__main__":
    B = {}
    t, C, *_ = table(); M = pickle.load(open(CACHE, "rb")); st = pd.read_pickle("/tmp/ml/hybrid_status.pkl"); st = st.assign(date=st.date.astype(str)).set_index("date").status.reindex(t.date).values
    B["nine"] = one("9:15 call", t[C].values.astype(float), C, t.date.values, t.good.values.astype(int), t.year.values, avg([M[x] for x in CORE])[0], st)
    e, g, yr, X = HC.e, HC.g, HC.yr, HC.todo; M2 = pickle.load(open(HC.F, "rb")); d = e.date.astype(str).values
    EV, EA = ["ev gb", "ev gb vis", "ev l2", "ev forest", "ev linear"], ["5am gb", "5am l2", "5am forest", "5am linear"]
    for name, mem, call, cols in (("evening", EV, avg([M2["ev gb"], M2["ev gb vis"]]), X["ev gb vis"][0]), ("early", EA, M2["5am l2"], X["5am l2"][0])):
        B[name] = one(name + " call", e[cols].values.astype(float), cols, d, np.asarray(g), yr, avg([M2[x] for x in mem])[0], base_calls(call, g, yr)[0])
    # ---- winter south wind
    import winter_south as WS
    from winter import lead
    from hybrid import member, gb, forest, linear
    E, Rn, cols, w, sd, y, _ = WS.tables(); c, W = E.core.values, E.winter.values; J = json.load(open("/tmp/tr2/ikitesurf_bluff_winter_2021_2026.json"))
    mk = [gb(l2_regularization=20.), forest(), lambda: linear()]
    from sklearn.isotonic import IsotonicRegression
    for lab, T, pre in (("south_eve", E, "w0_"), ("south_day", Rn, "w9_")):
        Z = HY.tidy(T[cols].values.astype(float)); m = avg([member(Z, y, W, f) for f in mk]); s = WS.stat(m, y, W, .06, .8); r, k = lead(m[0], y, .06, .8); gr = c & (s == "green")
        top = c & (m[0] >= .85); cap = (y[top].sum() + 1) / (top.sum() + 2)            # the chance shown never beats the surest group's real record
        i = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=cap).fit(m[0][c], y[c]); print(lab, "shown chance capped at", round(cap, 2))
        B[lab] = {"members": [{"model": f().fit(Z, y), "columns": [x if x == "doy" else pre + x for x in cols]} for f in mk], "red": float(r), "green": float(k), "calib": [i.X_thresholds_.tolist(), i.y_thresholds_.tolist()],
                  "test": {"likely": int(gr.sum()), "right": int(y[gr].sum()), "days": int(y[c].sum()), "missed": int((c & (y == 1) & (s == "red")).sum())}}; print(lab, B[lab]["test"], round(r, 3), round(k, 3))
    P = []
    for day in E.date[(y == 1)]:
        v = J.get(day) or {}
        if "mph" not in v: continue
        q = np.array(v["mph"], float); h = np.arange(len(q)) * 24 / len(q); u = (h >= 10) & (h < 19) & (q >= 16.7); P.append((h[u].min(), u.sum() * 24 / len(q), q[(h >= 10) & (h < 19)].max()))
    P = np.array(P); B["south_past"] = {"days": len(P), "start": float(np.median(P[:, 0])), "hours": float(np.median(P[:, 1])), "peak": float(np.median(P[:, 2])),
                       **json.load(open("/tmp/ml/south_extra.json"))}       # run south_notes.py first
    print("past south days", B["south_past"])
    joblib.dump(B, OUT, compress=3); print(os.path.getsize(OUT) // 1024, "KB")
