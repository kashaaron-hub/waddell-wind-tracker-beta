"""Winter Tomorrow: the live four-model evening call against the same average with the Week tab's winter model at one day out.

Both read a forecast out by the evening before (HRRR 00Z; GEFS, GFS and ECMWF 12Z). Whole winters held out, lines nested, November to
February judged. Small sample: about 54 good days, so the whole spread of settings is printed and nothing is picked from it.
    OMP_NUM_THREADS=1 python training/global_winter.py <train_table.pkl>
"""
from global_members import *  # noqa: F401,F403
from winter import lead, show
from sklearn.isotonic import IsotonicRegression


def status(m, y, W, c, miss, green):
    s = np.empty(len(y), object)
    for z in np.unique(W): q = (W != z) & c; r, k = lead(m[1][z][q], y[q], miss, green); p = m[0][W == z]; s[W == z] = np.where(p < r, "red", np.where(p >= k, "green", "orange"))
    return s


def shown_w(m, y, W, c):
    o = np.zeros(len(y))
    for z in np.unique(W): q = (W != z) & c; o[W == z] = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.99).fit(m[1][z][q], y[q]).predict(m[0][W == z])
    return log_loss(y[c], o[c], labels=[0, 1])


if __name__ == "__main__":
    O = pickle.load(open("/tmp/ml/winter_members.pkl", "rb")); inf, M4 = O["eve"]; w = pd.read_pickle(sys.argv[1]); w = w[(w.part == "winter") & (w.k == 1)].copy(); w["date"] = w.day.astype(str)
    F = [c for c in w if c[:2] in ("f_", "d_", "e_")] + ["s1", "c1"]; x = inf[["date"]].merge(w[["date", "good"] + F].rename(columns={"good": "g2"}), on="date", how="left"); has = x[F[0]].notna().values; c0 = inf.core.values.astype(bool)
    y, W = inf.good.values.astype(int), inf.winter.values; print("winter days", len(y), "core", c0.sum(), "core without global inputs", (c0 & ~has).sum(), "labels that differ", int((x.g2[has] != y[has]).sum())); c = c0 & has; print("judged", c.sum(), "good", y[c].sum())
    def mem(X, mk):                                            # train only on days that have the global inputs
        i = np.where(has)[0]; o, inn = member(X[i], y[i], W[i], mk); P = np.full(len(y), .1); P[i] = o; D = {}
        for z in np.unique(W): q = np.full(len(y), np.nan); q[i] = inn.get(z, np.full(len(i), np.nan)); D[z] = q
        return P, D
    wk = mem(x[F].values.astype(float), Pair); cut = lambda m: (m[0][c], {z: v[c] for z, v in m[1].items()}); Y, WW, one = y[c], W[c], np.ones(c.sum(), bool)
    four, wk = avg([cut(v) for v in M4.values()]), cut(wk); nine = avg([cut(v) for v in O["run9"][1].values()]) if (O["run9"][0].date.values == inf.date.values).all() else None
    D = {"live evening (four models)": four, "week model alone": wk, "five equal": avg([cut(v) for v in M4.values()] + [wk]), "half and half": avg([four, wk])}
    if nine is not None: day = avg([four, nine]); D.update({"live day call (both runs)": day, "day call + week, 3 equal": avg([four, nine, wk]), "day call + week 0.2": avg([four, nine, four, nine, wk])})
    for n, m in D.items(): print(f"{n:28s} raw {log_loss(Y, m[0]):.4f} shown {shown_w(m, Y, WW, one):.4f} by winter " + " ".join(f"{z}:{ll(m[0][WW==z], Y[WW==z]).mean():.3f}" for z in np.unique(WW)))
    for miss, gr in ((.06, .8), (.1, .8), (.1, .75), (.03, .8)):
        for n, m in D.items(): show(f"{n} {miss}/{gr}", status(m, Y, WW, one, miss, gr), Y, m[0])
    rs = np.random.RandomState(0); sh = []
    for s in range(20): p = rs.permutation(len(Y)); sh.append(log_loss(Y, avg([four, (wk[0][p], {z: v[p] for z, v in wk[1].items()})])[0]))
    print("half and half with shuffled Week chances", round(min(sh), 4), round(max(sh), 4))
    wid = pd.to_datetime(inf.date[c]).dt.strftime("%G%V").values; U = np.unique(wid); ix = [np.where(wid == u)[0] for u in U]
    for a, b in (("live evening (four models)", "five equal"), ("live evening (four models)", "half and half"), ("live day call (both runs)", "day call + week, 3 equal")):
        if b in D: d = ll(D[b][0], Y) - ll(D[a][0], Y); bs = [d[np.concatenate([ix[j] for j in np.random.RandomState(i).randint(0, len(U), len(U))])].mean() for i in range(1000)]; print(f"{b} against {a}: {d.mean():+.4f}, 95% {np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}")
