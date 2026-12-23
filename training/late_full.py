"""Evening forecast hours inside the 9am model: refit with the 8 columns against 8 slid-to-wrong-dates columns.
    python training/late_full.py"""
from residual_test import *  # noqa
from joblib import Parallel, delayed

def one(X, y, yr): return oof(X, y, yr, gb())
if __name__ == "__main__":
    t, C, *_ = table(); y, yr = t.good.values.astype(int), t.year.values; X = t[C].values.astype(float); L = late_cols().reindex(t.date).values.astype(float)
    s = pd.read_pickle("/tmp/ml/hybrid_status.pkl"); st = s.assign(date=s.date.astype(str)).set_index("date").status.reindex(t.date).values
    rng = np.random.default_rng(1); jobs = [X, np.hstack([X, L])] + [np.hstack([X, slide(L, yr, rng)]) for _ in range(24)]
    P = Parallel(n_jobs=2)(delayed(one)(j, y, yr) for j in jobs); l = np.array([ll(p, y) for p in P]); lost, hard = (y == 1) & (st == "red"), st == "orange"
    for lab, m in (("all", np.ones(len(y), bool)), ("undecided", hard), ("missed goods", lost), ("bad days called red", (y == 0) & (st == "red"))):
        v = l[:, m].mean(1); n = v[2:]; print(f"{lab:20s} without {v[0]:.4f} with {v[1]:.4f} | slid: mean {n.mean():.4f} range {n.min():.4f}-{n.max():.4f} | z {(v[1]-n.mean())/n.std():+.1f}")
    print("per year", [f"{k}: {l[0][yr==k].mean():.3f}->{l[1][yr==k].mean():.3f}" for k in np.unique(yr)])
    pickle.dump(P, open("/tmp/ml/late_full.pkl", "wb"))
