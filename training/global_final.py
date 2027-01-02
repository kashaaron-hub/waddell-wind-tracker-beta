"""The version of global_five.py that would go live: the Week model as now shipped (learns from two days out too, three model kinds).

Prints the candidate against today's NDF-2 on the same 1,086 days, held out and nested, then the checks a gain must survive: each season
on its own, Week chances shuffled within a month, hard days, one model left out at a time. Saves the chances for train_hybrid.py.
    OMP_NUM_THREADS=1 python training/global_final.py <train_table.pkl> [--write]
"""
from global_five import *  # noqa: F401,F403
sys.path.insert(0, os.path.join(HERE, "week_ahead"))
import train_week as TW  # noqa: E402
OUTF = "/tmp/ml/global_final.pkl"


def week_member(path, dates, yr, full):
    t = pd.read_pickle(path); t = t[t.part == "summer"]; cols = [c for c in t if c[:2] in ("f_", "d_") and c not in ("f_ns", "f_ew")] + ["s1", "c1"] + ([c for c in t if c[:2] == "e_"] if full else [])
    q = t[t.k == 1].copy(); q["date"] = q.day.astype(str); q = q.set_index("date").loc[dates]; S = sorted(set(yr)); assert (q.season.values == yr).all()
    def one(out, y): return TW.say(TW.fit(t[~t.season.isin(out)], "summer", 1, cols), q[yr == y])[0]
    J = [((y,), y) for y in S] + [((y, z), z) for y in S for z in S if z != y]; R = dict(zip(J, Parallel(4)(delayed(one)(*j) for j in J)))
    o, inn = np.zeros(len(yr)), {}
    for y in S:
        o[yr == y] = R[(y,), y]; p = np.full(len(yr), np.nan)
        for z in S:
            if z != y: p[yr == z] = R[(y, z), z]
        inn[y] = p
    return o, inn


def six_call(m, g, yr, miss=.05, green=.95):
    """Lines for the six-model evening call, and its held-out record. Approved by the owner 2027-01-02."""
    r, k = thresholds(m[0], g, miss, green); c = calls(m, g, yr, miss, green)
    return {"red": float(r), "green": float(k), "test": {"green_right": float(g[c == 2].mean()), "red_miss": float((c[g == 1] == 0).mean()), "decided": float((c != 1).mean()), "right": float(((m[0] >= .5) == (g == 1)).mean())}}


if __name__ == "__main__":
    e, g, yr = HC.e, HC.g, HC.yr; _, M = pickle.load(open(F5, "rb")); W = {n: week_member(sys.argv[1], e.date.values, yr, f) for n, f in (("full", True), ("noaa", False))}; pickle.dump(W, open(OUTF, "wb"))
    five = [M[n] for n in FIVE]; live = mix([M["ev gb"], M["ev gb vis"]]); D = {"live call": live, "live %: five": avg(five), "week alone": W["full"], "six": avg(five + [W["full"]]), "six, NOAA only": avg(five + [W["noaa"]]), "pair + week": mix([live, W["full"]])}
    for n, m in D.items(): print(f"{n:16s} raw {log_loss(g, m[0]):.4f} shown {shown(m, g, yr):.4f} by season " + " ".join(f"{ll(m[0][yr==y], g[yr==y]).mean():.3f}" for y in np.unique(yr)))
    tell("TODAY'S CALL .06/.94", calls(live, g, yr, .06, .94), g)
    for a, b in ((.06, .94), (.055, .945), (.05, .95), (.045, .955)):
        for n in ("six", "six, NOAA only", "pair + week", "live %: five"): tell(f"{n} {a}/{b}", calls(D[n], g, yr, a, b), g)
    a, b = calls(live, g, yr, .06, .94), calls(D["six"], g, yr, .05, .95); bad = lambda c: ((c == 2) & (g == 0)) | ((c == 0) & (g == 1))
    print("wrong calls by season, today", [int(bad(a)[yr == y].sum()) for y in np.unique(yr)], "six", [int(bad(b)[yr == y].sum()) for y in np.unique(yr)]); print("decided by season, today", [round(100 * (a[yr == y] != 1).mean()) for y in np.unique(yr)], "six", [round(100 * (b[yr == y] != 1).mean()) for y in np.unique(yr)])
    print("from/to (red, yellow, green):"); print(pd.crosstab(pd.Series(a, name="today"), pd.Series(b, name="six"), values=g, aggfunc=["size", "mean"]).round(2))
    key = pd.to_datetime(e.date).dt.strftime("%Y%m").values; S = []
    for s in range(20):
        r = np.random.RandomState(s); p = np.arange(len(g))
        for k in np.unique(key): i = np.where(key == k)[0]; p[i] = r.permutation(i)
        S.append(log_loss(g, avg(five + [(W["full"][0][p], {y: v[p] for y, v in W["full"][1].items()})])[0]))
    print(f"six with shuffled Week chances {min(S):.4f}..{max(S):.4f}"); [print(f"without {n}: {shown(avg([M[x] for x in FIVE if x != n] + [W['full']]), g, yr):.4f}", end="  ") for n in FIVE]; print()
    wid = pd.to_datetime(e.date).dt.strftime("%G%V").values; U = np.unique(wid); ix = [np.where(wid == u)[0] for u in U]; f = lambda m: np.concatenate([[0]]) if m is None else m[0]
    def sh(m):
        s = np.zeros(len(g))
        for y in np.unique(yr): q = yr != y; s[~q] = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.99).fit(m[1][y][q], g[q]).predict(m[0][~q])
        return s
    from sklearn.isotonic import IsotonicRegression
    for n, d in (("raw", ll(D["six"][0], g) - ll(D["live %: five"][0], g)), ("shown", ll(sh(D["six"]), g) - ll(sh(D["live %: five"]), g))): bs = [d[np.concatenate([ix[j] for j in np.random.RandomState(i).randint(0, len(U), len(U))])].mean() for i in range(1000)]; print(f"six against five, {n}: {d.mean():+.4f}, 95% {np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}, seasons better {sum(d[yr == y].mean() < 0 for y in np.unique(yr))}")
    if "--write" in sys.argv:                                  # add the six-member calibration to the live bundle, touching nothing else
        import joblib
        f = os.path.join(HERE, "..", "backend", "waddell", "hybrid.joblib"); B = joblib.load(f); i = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.99).fit(D["six"][0], g)
        B["evening"]["calib_week"] = [i.X_thresholds_.tolist(), i.y_thresholds_.tolist()]; B["evening"]["six"] = six_call(D["six"], g, yr); joblib.dump(B, f, compress=3); print(B["evening"]["six"], "wrote calib_week,", len(i.X_thresholds_), "points")
