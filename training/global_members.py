"""Do the Week forecast's inputs help TOMORROW (evening call) and TODAY (9 AM call)? (own idea, 2027-01-02)

Tomorrow's model reads one source, last evening's HRRR run. The Week tab reads three global models (GEFS mean, GFS, ECMWF) from the
12Z run, which is out by noon, and its one-day-out model scored 0.277 log loss on its own. Two different looks at the same day are
worth averaging, so this scores: the live pair, the Week model at one day out, their average at a few weights, and the same average
with the Week member's chances shuffled inside each season (a control: it must do harm). Nested throughout: each season is predicted
from the others, and cutoffs for a season come from chances made inside the other five.
    OMP_NUM_THREADS=1 python training/global_members.py <train_table.pkl>
"""
import sys
from hybrid import *  # noqa: F401,F403
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier as HC
from sklearn.metrics import log_loss
CACHE2 = "/tmp/ml/global_members.pkl"


class Pair:
    """The Week tab's own recipe: a logistic fit and a small boosted tree, averaged."""
    def __init__(s, cols=None): s.cols = cols
    def fit(s, X, g):
        s.m = [make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), LogisticRegression(C=.03, max_iter=500)).fit(X, g),
               HC(max_depth=3, learning_rate=.04, max_iter=120, l2_regularization=5, min_samples_leaf=30, random_state=0).fit(X, g)]; return s
    def predict_proba(s, X): return np.mean([m.predict_proba(X) for m in s.m], 0)


def mix(ms, w=None):
    w = np.ones(len(ms)) / len(ms) if w is None else np.asarray(w, float)
    return sum(a * m[0] for a, m in zip(w, ms)), {y: sum(a * m[1][y] for a, m in zip(w, ms)) for y in ms[0][1]}


def line(lab, m, g, yr, L0=None, sub=None, red=.06, green=.94):
    r, c = np.zeros(len(g)), np.zeros(len(g))
    for y in np.unique(yr): b = yr != y; r[~b], c[~b] = thresholds(m[1][y][b], g[b], red, green)
    o = score(m[0], g, (r, c), np.ones(len(g), bool)); l = ll(m[0], g); L = np.array([l[yr == y].mean() for y in np.unique(yr)])
    print(f"{lab:36s} ll {log_loss(g, m[0]):.4f} red_miss {100*o['red_miss']:.2f} greens {100*o['green_right']:.2f} decided {100*o['decided']:.1f} right {100*o['right']:.1f}" + ("" if L0 is None else f" seasons better {(L < L0).sum()}") + " | " + " ".join(f"{x:.3f}" for x in L), flush=True)
    return L, np.where(m[0] < r, 0, np.where(m[0] >= c, 2, 1))


def week1(path, k=1):
    w = pd.read_pickle(path); w = w[(w.part == "summer") & (w.k == k)].copy(); w["date"] = w.day.astype(str)
    F = [c for c in w if c[:2] in ("f_", "d_", "e_") and c not in ("f_ns", "f_ew")] + ["s1", "c1"]
    return w[["date"] + F].rename(columns={c: "w_" + c for c in F}), ["w_" + c for c in F]


def members(path):
    t, C, _, ev, _ = table(); w, F = week1(path); t = t.merge(w, on="date", how="left"); g, yr = t.good.values.astype(int), t.year.values
    plain = [c for c in ev if "_me_" in c]; vis = plain + [c for c in ev if "_vi_" in c]; noaa = [c for c in F if not c.startswith("w_e_")]
    J = {"plain": (plain + ["doy"], gb()), "vis": (vis + ["doy"], gb()), "week": (F, Pair), "week noaa": (noaa, Pair), "live9": (C, gb()), "live9+week cols": (C + F, gb()), "ev+week cols": (vis + ["doy"] + F, gb())}
    M = dict(zip(J, Parallel(4)(delayed(member)(t[c].values.astype(float), g, yr, mk) for c, mk in J.values())))
    print("days", len(t), "week inputs missing on", int(t[F[0]].isna().sum()), t[F[0]].isna().groupby(t.year).sum().to_dict())
    pickle.dump((t[["date", "year", "good"]], M), open(CACHE2, "wb")); return t, M


if __name__ == "__main__":
    t, M = pickle.load(open(CACHE2, "rb")) if os.path.exists(CACHE2) else members(sys.argv[1]); g, yr = t.good.values.astype(int), t.year.values
    live = mix([M["plain"], M["vis"]]); print("TOMORROW"); L0, c0 = line("live pair (HRRR)", live, g, yr)
    line("week model alone", M["week"], g, yr, L0); line("one model, both sets of columns", M["ev+week cols"], g, yr, L0)
    for w in (.3, .5, .7): _, c1 = line(f"live pair + week, weight {w}", mix([live, M["week"]], [1 - w, w]), g, yr, L0)
    line("same at 0.5, NOAA only", mix([live, M["week noaa"]]), g, yr, L0)
    print("TODAY"); L0, _ = line("live 9am", M["live9"], g, yr); line("one model, both sets of columns", M["live9+week cols"], g, yr, L0)
    for w in (.15, .3, .5): line(f"live 9am + week, weight {w}", mix([M["live9"], M["week"]], [1 - w, w]), g, yr, L0)
    line("live 9am + live pair + week", mix([M["live9"], live, M["week"]], [.5, .2, .3]), g, yr, L0)
