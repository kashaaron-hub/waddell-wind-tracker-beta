"""NDF-2 on its own 1,086 days: does the Week model at one day out add to the FIVE models behind the percentage shown?

global_members.py compared it with the pair that makes the call. This is the harder comparison, plus the versions a real gain should
survive: an older global run (two days out), NOAA only, the logistic half alone, the tree half alone, each season left out.
    OMP_NUM_THREADS=1 python training/global_five.py <train_table.pkl>
"""
from global_tradeoff import *  # noqa: F401,F403
import hybrid_calls_data as HC
FIVE, F5 = ("ev gb", "ev gb vis", "ev l2", "ev forest", "ev linear"), "/tmp/ml/global_five.pkl"
logi = lambda: make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), LogisticRegression(C=.03, max_iter=500))
tree = lambda: HB(max_depth=3, learning_rate=.04, max_iter=120, l2_regularization=5, min_samples_leaf=30, random_state=0)
from sklearn.ensemble import HistGradientBoostingClassifier as HB  # noqa: E402

if __name__ == "__main__":
    e, g, yr = HC.e, HC.g, HC.yr
    if os.path.exists(F5): W, M = pickle.load(open(F5, "rb"))
    else:
        W, J = {}, {}
        for k in (1, 2):
            w, F = week1(sys.argv[1], k); x = e[["date"]].merge(w, on="date", how="left"); print("out", k, "blank days", int(x[F[0]].isna().sum())); N = [c for c in F if not c.startswith("w_e_")]
            J[f"week {k}"] = (x[F], Pair)
            if k == 1: J["week noaa"], J["week logistic"], J["week tree"] = (x[N], Pair), (x[F], logi), (x[F], tree)
        J.update({n: (e[HC.todo[n][0]], HC.todo[n][1]) for n in FIVE})
        R = dict(zip(J, Parallel(4)(delayed(member)(X.values.astype(float), g, yr, mk) for X, mk in J.values()))); W, M = {k: v for k, v in R.items() if k.startswith("week")}, {n: R[n] for n in FIVE}; pickle.dump((W, M), open(F5, "wb"))
    live, five, w = mix([M["ev gb"], M["ev gb vis"]]), avg([M[n] for n in FIVE]), W["week 1"]
    D = {"live pair (makes the call)": live, "live pair + week": mix([live, w]), "five models (the % shown)": five, "five + week (6 equal)": avg([M[n] for n in FIVE] + [w]), "five + week, half each": avg([five, w]), "five + week, 0.3": mix([five, w], [.7, .3])}
    D.update({f"five + {k}, half each": avg([five, v]) for k, v in W.items() if k != "week 1"})
    for lab, m in D.items(): print(f"{lab:34s} raw {log_loss(g, m[0]):.4f} shown {shown(m, g, yr):.4f} by season " + " ".join(f"{ll(m[0][yr==y], g[yr==y]).mean():.3f}" for y in np.unique(yr)))
    for miss, green in ((.06, .94), (.05, .95), (.04, .96)):
        for lab, m in D.items(): tell(f"{lab} @ {miss}/{green}", calls(m, g, yr, miss, green), g)
    wid = pd.to_datetime(e.date).dt.strftime("%G%V").values; U = np.unique(wid); ix = [np.where(wid == u)[0] for u in U]
    for a, b in (("live pair (makes the call)", "live pair + week"), ("five models (the % shown)", "five + week, half each"), ("live pair (makes the call)", "five models (the % shown)")):
        d = ll(D[b][0], g) - ll(D[a][0], g); bs = [d[np.concatenate([ix[j] for j in np.random.RandomState(i).randint(0, len(U), len(U))])].mean() for i in range(1000)]; print(f"{b} against {a}: {d.mean():+.4f}, 95% {np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}")
