"""Does new data explain what the current forecast gets WRONG?

Base = the held-out averaged chance we show. Each group is added to it (logistic with the base logit as an input, and a
small tree model), seasons held out. The null keeps each input's own weather rhythm but slides it to the wrong dates
within the season, so a gain must come from the right day, not from extra columns or from the time of year.
Columns were fixed 2026-12-22 before any result was seen.
    python training/residual_test.py fog | wide
"""
import sys, pickle
from hybrid import *  # noqa: F401,F403
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
DAT = "/tmp/dat"


def fog():
    f = pd.concat([pd.read_csv(f"{DAT}/{y}_fog.csv", usecols=["date", "time_pt", "coast", "offshore", "mbay", "hills"]) for y in range(2021, 2027)])
    p = f.pivot_table(index="date", columns="time_pt", values=["coast", "offshore", "mbay", "hills"])
    g = lambda b, h: p[b][h]
    return {f"fog at {h}": pd.DataFrame({"coast": g("coast", h), "mbay": g("mbay", h), "hills": g("hills", h), "coast_chg": g("coast", h) - g("coast", "09:00"),
            "mbay_chg": g("mbay", h) - g("mbay", "09:00"), "off_minus_coast": g("offshore", h) - g("coast", h)}) for h in ("09:00", "10:30", "11:30", "13:00")} | {
            "fog 7 to 9 (live now)": pd.DataFrame({"c": g("coast", "09:00") - g("coast", "07:00"), "m": g("mbay", "09:00") - g("mbay", "07:00")})}


def wide():
    x = pd.concat([pd.read_csv(f"{DAT}/{y}_hrrr_wide.csv") for y in range(2021, 2027)])
    nw = -(x.u_kt * np.sin(np.radians(315)) + x.v_kt * np.cos(np.radians(315))); x["nw"] = nw
    a, b = x[x.valid_pt == "09:00"], x[x.valid_pt != "09:00"]
    P = lambda d, v: d.pivot_table(index="date", columns=["point", "level_mb"], values=v, aggfunc="mean")
    H, T, W, H9, T9 = P(b, "hgt_m"), P(b, "t_f"), P(b, "nw"), P(a, "hgt_m"), P(a, "t_f")
    S = b.drop_duplicates(["date", "valid_pt", "point"]).pivot_table(index="date", columns="point", values="mslp_mb", aggfunc="mean")
    def chg(s):
        s = s.copy(); s.index = pd.to_datetime(s.index); r = s - s.shift(1, freq="D").reindex(s.index); r.index = r.index.strftime("%Y-%m-%d"); return r
    D = pd.DataFrame
    r = load(DAT, "lag2_hrrr_x", "run9"); r = r[r.point == "waddell"].copy(); r["nw"] = -(r.u_kt * np.sin(np.radians(315)) + r.v_kt * np.cos(np.radians(315)))
    def surf(c): q = r.groupby("date")[c].mean(); q.index = q.index.astype(str); return q
    return {"500 mb pattern": D({"h": H["waddell_off", 500], "we": H["off_w", 500] - H["reno", 500], "ns": H["bight", 500] - H["eureka", 500], "d24": chg(H9["waddell_off", 500])}),
            "850 mb heights": D({"we": H["off_w", 850] - H["sac", 850], "nwse": H["off_nw", 850] - H["conception", 850], "d24": chg(H9["waddell_off", 850])}),
            "850 mb temperature (lid)": D({"t850": T["waddell_off", 850], "t925": T["waddell_off", 925], "d24": chg(T9["waddell_off", 850])}),
            "wind aloft": D({"n850": W["waddell_off", 850], "n700": W["waddell_off", 700], "n925": W["b46012", 925]}),
            "Pacific High shape": D({"off_sac": S.off_w - S.sac, "nw_veg": S.off_nw - S.vegas, "eur_con": S.eureka - S.conception, "tilt": S.off_nw - S.off_w}),
            "ridge vs beach (trapped/spilling)": D({"shear": W["ridge", 925] - surf("nw"), "ne": -(P(b, "u_kt")["ridge", 925] + P(b, "v_kt")["ridge", 925]) / 2 ** .5, "warm": T["ridge", 925] - surf("t_f")}),
            "coast and valley legs (ACV-SFO-MRY-BFL)": D({"north": S.eureka - S.b46012, "central": S.b46012 - S.conception, "inland": S.b46012 - S.bakersfield}),
            "inland lows": D({"bak_sto": S.bakersfield - S.stockton, "nap_sto": S.napa - S.stockton, "veg_sac": S.vegas - S.sac})}


def late_cols():
    """5-7pm from the 7am run, next to the 1-4pm hours the live model already reads."""
    f = lambda sfx, k: load(DAT, sfx, k)
    r, e = f("lag2_hrrr_x_late", "late"), f("lag2_hrrr_x", "run9")
    out = {}
    for x in (r, e): x["date"] = x.date.astype(str); x["nw"] = -(x.u_kt * np.sin(np.radians(315)) + x.v_kt * np.cos(np.radians(315)))
    g = lambda x, p, c, how="mean": x[x.point == p].groupby("date")[c].agg(how)
    for p, n in (("waddell_off", "off"), ("waddell", "beach"), ("b46012", "b12")):
        out[f"lt_{n}"] = g(r, p, "nw"); out[f"lt_{n}_build"] = g(r, p, "nw") - g(e, p, "nw")
    out["lt_max"] = np.maximum(g(r, "waddell_off", "nw", "max"), g(e, "waddell_off", "nw", "max"))
    out["lt_grad"] = g(r, "waddell_off", "mslp_mb") - g(r, "sac", "mslp_mb")
    return pd.DataFrame(out)


def late():
    d = late_cols(); return {"5-7pm wind": d[["lt_off", "lt_beach", "lt_b12"]], "still building after 4pm": d[["lt_off_build", "lt_beach_build", "lt_b12_build"]], "all evening hours": d}


def lr(): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=.3, max_iter=500))
def tree(): return HistGradientBoostingClassifier(max_depth=2, learning_rate=.04, max_iter=60, min_samples_leaf=30, l2_regularization=20.)


def oof(X, y, yr, mk):
    p = np.zeros(len(y))
    for k in np.unique(yr): a = yr != k; p[~a] = mk().fit(X[a], y[a]).predict_proba(X[~a])[:, 1]
    return p


def slide(X, yr, rng):
    o = X.copy()
    for k in np.unique(yr): i = np.where(yr == k)[0]; o[i] = X[np.roll(i, rng.integers(10, len(i) - 10))]
    return o


if __name__ == "__main__":
    t = table()[0]; M = pickle.load(open(CACHE, "rb")); b = avg([M[x] for x in CORE])[0]; z = np.log(b / (1 - b))[:, None]
    y, yr = t.good.values.astype(int), t.year.values; s = pd.read_pickle("/tmp/ml/hybrid_status.pkl").set_index("date"); s.index = s.index.astype(str); st = s.status.reindex(t.date).values
    hard = st == "orange"; lost = (y == 1) & (st == "red"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    print(f"{len(y)} days | base log loss {ll(b, y).mean():.4f} | undecided {hard.sum()} ({y[hard].sum()} good), good days called red {lost.sum()}")
    B = {n: oof(z, y, yr, mk) for n, mk in (("linear", lr), ("tree", tree))}
    for n, p in B.items(): print(f"  base refit {n}: {ll(p, y).mean():.4f}")
    for g, f in globals()[sys.argv[1]]().items():
        if len(sys.argv) > 3 and sys.argv[3] not in g: continue
        X = f.reindex(t.date).values.astype(float); out = []
        for n, mk in (("linear", lr), ("tree", tree)):
            real = oof(np.hstack([z, X]), y, yr, mk); d = lambda p, m=slice(None): (ll(p, y)[m] - ll(B[n], y)[m]).mean()
            rng = np.random.default_rng(0); nn = N if n == "linear" else max(24, N // 4); nul = [oof(np.hstack([z, slide(X, yr, rng)]), y, yr, mk) for _ in range(nn)]
            r = d(real); q = np.array([d(p) for p in nul]); rh = d(real, hard); qh = np.array([d(p, hard) for p in nul]); rl = d(real, lost); ql = np.array([d(p, lost) for p in nul])
            w = sum((ll(real, y)[yr == k].mean() < ll(B[n], y)[yr == k].mean()) for k in np.unique(yr))
            out.append(f"{n}: all {r:+.4f} (better than {100*(q > r).mean():.0f}% of nulls, {w}/6 yrs) | undecided {rh:+.3f} ({100*(qh > rh).mean():.0f}%) | missed goods {rl:+.3f} ({100*(ql > rl).mean():.0f}%)")
        print(f"{g:26s} have {100*np.isfinite(X).all(1).mean():.0f}% | " + "\n".ljust(30).join(out), flush=True)
