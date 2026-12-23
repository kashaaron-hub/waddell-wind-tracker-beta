"""Members of a hybrid 9am call, and ways to combine them. Everything held out; combinations are nested.

Stage 1 (python training/hybrid.py members): each member's held-out chance, plus for every held-out year the
chances made inside the other five (so weights and cutoffs never see the year they are graded on).
Stage 2 (python training/hybrid.py combine): averages, learned weights, and a second look at hard days.
"""
import os, pickle, sys
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend")]
from input_value_map import conditions, ll  # noqa: E402
from scoreboard import BAND, NOT_LIVE, PARAMS, base_features, score, thresholds  # noqa: E402
from wx_groups import extra_frame, fcst13, load  # noqa: E402
CACHE = "/tmp/ml/hybrid.pkl"


def table():
    t = pd.read_pickle("/tmp/ml/f9_live.pkl"); t = t[pd.to_datetime(t.date).dt.month.between(4, 9)].reset_index(drop=True); t["date"] = t.date.astype(str)
    C = base_features(t, exclude=NOT_LIVE + BAND)
    for pre, name, kind in (("a5_", "lag4_hrrr_x", "run9"), ("ev_", "_hrrr_x", "eve")):
        r = load("/tmp/dat", name, kind); b = fcst13(r).merge(extra_frame(r, "mx_"), on="date"); b.columns = ["date"] + [pre + c for c in b.columns[1:]]
        t = t.merge(b, on="date", how="left")
    a5, ev = [c for c in t if c.startswith("a5_")], [c for c in t if c.startswith("ev_")]
    # how the forecast has moved from last night to 5am to 7am, and how far apart the three runs are
    tr = {}
    for k in ("me_waddell_off_nw_mean", "me_waddell_nw_mean", "me_b46012_nw_mean", "me_grad_off_sjc", "me_grad_sfo_sac", "me_sac_minus_beach", "mx_pbl_off", "mx_vi_off"):
        v = np.column_stack([t[k], t["a5_" + k], t["ev_" + k]]); tr["tr_" + k] = v[:, 0] - v[:, 2]; tr["sp_" + k] = v.max(1) - v.min(1)
    t = pd.concat([t, pd.DataFrame(tr)], axis=1)
    return t, C, a5, ev, list(tr)


def gb(**k): return lambda: H(**{**PARAMS, **k})
def forest(seed=0): return lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(400, min_samples_leaf=4, max_features=.3, n_jobs=2, random_state=seed))
def linear(): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=.01, max_iter=3000))


def member(X, g, yr, mk):
    o, inn = np.zeros(len(g)), {}
    for y in np.unique(yr):
        tr = yr != y; o[~tr] = mk().fit(X[tr], g[tr]).predict_proba(X[~tr])[:, 1]; p = np.full(len(g), np.nan)
        for z in np.unique(yr[tr]): a = tr & (yr != z); p[yr == z] = mk().fit(X[a], g[a]).predict_proba(X[yr == z])[:, 1]
        inn[y] = p
    return o, inn


def rep(lab, m, g, yr, cond=None, quiet=False):
    r, k = np.zeros(len(g)), np.zeros(len(g))
    for y in np.unique(yr): tr = yr != y; r[~tr], k[~tr] = thresholds(m[1][y][tr], g[tr], .06, .94)
    s = score(m[0], g, (r, k), np.ones(len(g), bool)); l = ll(m[0], g)
    if not quiet: print(f"{lab:38s} ll {l.mean():.4f} red_miss {100*s['red_miss']:.1f} green_right {100*s['green_right']:.1f} decided {100*s['decided']:.1f} right {100*s['right']:.1f} yrs " + " ".join(f"{l[yr==y].mean():.3f}" for y in np.unique(yr)), flush=True)
    return np.where(m[0] < r, "red", np.where(m[0] >= k, "green", "orange"))


if __name__ == "__main__" and sys.argv[1] == "members":
    t, C, a5, ev, tr = table(); g, yr = t.good.values.astype(int), t.year.values
    M = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    noh = [c for c in C if not c.startswith(("h_", "me_", "mx_"))]
    todo = {"live": (C, gb()), "5am": (a5 + ["doy"], gb()), "evening": (ev + ["doy"], gb()), "trend": (C + tr, gb()), "all runs": (C + a5 + ev + tr, gb()),
            "live l2=20": (C, gb(l2_regularization=20.)), "slow": (C, gb(learning_rate=.02, max_iter=400, max_leaf_nodes=8, l2_regularization=10., max_features=.3, random_state=0)),
            "slow all runs": (C + a5 + ev + tr, gb(learning_rate=.02, max_iter=400, max_leaf_nodes=8, l2_regularization=10., max_features=.3, random_state=0)),
            "forest": (C, forest()), "forest all runs": (C + a5 + ev + tr, forest()), "linear": (C, linear.__call__ and (lambda: linear())), "no forecast": (noh, gb())}
    for n, (c, mk) in todo.items():
        if n in M: continue
        M[n] = member(t[c].values.astype(float), g, yr, mk); rep(n, M[n], g, yr); pickle.dump(M, open(CACHE, "wb"))


lo = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
inv = lambda z: 1 / (1 + np.exp(-z))


def avg(ms): return inv(np.mean([lo(m[0]) for m in ms], 0)), {y: inv(np.mean([lo(m[1][y]) for m in ms], 0)) for y in ms[0][1]}


def greedy(M, names, g, yr, rounds=6):
    """Pick members one at a time (repeats allowed) by log loss INSIDE the training years, then average them."""
    o, inn, picks = np.zeros(len(g)), {}, {}
    def choose(P, mask):
        ch = []
        for _ in range(rounds):
            best = min(names, key=lambda n: ll(inv(np.mean([P[c][mask] for c in ch + [n]], 0)), g[mask]).mean()); ch.append(best)
        return ch
    for y in np.unique(yr):
        tr = yr != y; P = {n: lo(np.nan_to_num(M[n][1][y], nan=.5)) for n in names}; ch = choose(P, tr); picks[int(y)] = ch
        o[~tr] = inv(np.mean([lo(M[c][0][~tr]) for c in ch], 0)); p = np.full(len(g), np.nan)
        for z in np.unique(yr[tr]):
            c2 = choose(P, tr & (yr != z)); p[yr == z] = inv(np.mean([P[c][yr == z] for c in c2], 0))
        inn[y] = p
    return (o, inn), picks


def stack(M, names, g, yr, Z=None, C=.05):
    """Learned weights, optionally moved by the day's conditions Z."""
    def feat(k, m): 
        q = np.column_stack([lo(np.nan_to_num(k(n)[m], nan=.5)) for n in names]); s = q.std(1, keepdims=True)
        return np.column_stack([q, s] + ([] if Z is None else [Z[m]] + [(q[:, [i]] - q.mean(1, keepdims=True)) * Z[m] for i in range(q.shape[1])]))
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)); o, inn = np.zeros(len(g)), {}
    for y in np.unique(yr):
        tr = yr != y; k = lambda n: M[n][1][y]; o[~tr] = mk().fit(feat(k, tr), g[tr]).predict_proba(feat(lambda n: M[n][0], ~tr))[:, 1]; p = np.full(len(g), np.nan)
        for z in np.unique(yr[tr]): a = tr & (yr != z); p[yr == z] = mk().fit(feat(k, a), g[a]).predict_proba(feat(k, yr == z))[:, 1]
        inn[y] = p
    return o, inn


if __name__ == "__main__" and sys.argv[1] == "combine":
    t, C, a5, ev, tr = table(); g, yr = t.good.values.astype(int), t.year.values; M = pickle.load(open(CACHE, "rb"))
    base = rep("live today", M["live"], g, yr); hard = base == "orange"
    def full(lab, m):
        s = rep(lab, m, g, yr); w = lambda q: f"{(s[q]!='orange').sum()} called, {((s[q]=='green')&(g[q]==1)).sum()+((s[q]=='red')&(g[q]==0)).sum()} right"
        e = lambda s_: int(((s_ == 'green') & (g == 0)).sum() + ((s_ == 'red') & (g == 1)).sum())
        print(f"      on today's {hard.sum()} undecided days: {w(hard)} | total wrong calls {e(base)} -> {e(s)}", flush=True); return s
    K = {}
    A = {"three times of day (evening+5am+9am)": ["live", "5am", "evening"], "three kinds (l2=20+forest+linear)": ["live l2=20", "forest", "linear"],
         "slow+forest+linear": ["slow", "forest", "linear"], "l2=20 + 5am + evening": ["live l2=20", "5am", "evening"],
         "l2=20+slow all runs+forest all runs": ["live l2=20", "slow all runs", "forest all runs"], "everything but no-forecast": [n for n in M if n != "no forecast"], "everything": list(M)}
    full("one model, l2=20", M["live l2=20"])
    for n, ms in A.items(): K[n] = avg([M[x] for x in ms]); full("avg: " + n, K[n])
    gr, picks = greedy(M, list(M), g, yr); full("greedy pick (inside training years)", gr); print("     ", picks)
    core = ["live l2=20", "slow all runs", "forest all runs", "linear", "5am", "evening"]
    full("learned weights", stack(M, core, g, yr)); CO = conditions(t); Z = np.column_stack([v.astype(float) for k, v in CO.items() if k != "all"])
    full("learned weights + conditions", stack(M, core, g, yr, Z, .01))


def base_calls(m, g, yr):
    """Held-out calls, and the same calls made inside each held-out year's training seasons."""
    o, inn = np.empty(len(g), object), {}
    st = lambda p, r, k: np.where(p < r, "red", np.where(p >= k, "green", "orange"))
    for y in np.unique(yr):
        tr = yr != y; r, k = thresholds(m[1][y][tr], g[tr], .06, .94); o[~tr] = st(m[0][~tr], r, k)
        s = np.empty(len(g), object)
        for z in np.unique(yr[tr]):
            a = tr & (yr != z); r2, k2 = thresholds(m[1][y][a], g[a], .06, .94); s[yr == z] = st(m[1][y][yr == z], r2, k2)
        inn[y] = s
    return o, inn


def hard_cuts(p, y, right, floor):
    """On undecided days: the lowest green line and the highest red line that were `right` often enough."""
    k = next((c for c in np.unique(p) if (p >= c).sum() >= floor and y[p >= c].mean() >= right), 2.)
    r = next((c for c in np.unique(p)[::-1] if (p <= c).sum() >= floor and 1 - y[p <= c].mean() >= right), -1.)
    return r, k


def cascade(base, second, g, yr, right=.85, floor=8, veto=True):
    """The first model's call stands. Undecided: the second opinion calls it, on lines set on past undecided
    days. Decided but the second opinion calls the opposite: undecided."""
    B, Bi = base_calls(base, g, yr); S, _ = base_calls(second, g, yr); out = B.copy()
    for y in np.unique(yr):
        tr, te = yr != y, yr == y; h = tr & (Bi[y] == "orange"); r, k = hard_cuts(second[1][y][h], g[h], right, floor)
        u = te & (B == "orange"); out[u & (second[0] >= k)] = "green"; out[u & (second[0] <= r)] = "red"
    if veto: out[((B == "green") & (S == "red")) | ((B == "red") & (S == "green"))] = "orange"
    return B, out


def tell(lab, s, g, yr, B=None):
    good = g == 1; w = ((s == "green") & ~good) | ((s == "red") & good)
    print(f"{lab:44s} red_miss {100*(s[good]=='red').mean():.1f} green_right {100*good[s=='green'].mean():.1f} red_right {100*(~good)[s=='red'].mean():.1f} decided {100*(s!='orange').mean():.1f} wrong {w.sum()}"
          + ("" if B is None else f" | hard days {(B=='orange').sum()}: called {((B=='orange')&(s!='orange')).sum()}, right {(((B=='orange')&(s!='orange'))&~w).sum()}; taken back {((B!='orange')&(s=='orange')).sum()} (were wrong {(((B=='green')&~good|(B=='red')&good)&(s=='orange')).sum()})")
          + " | wrong/yr " + " ".join(str(int(w[yr == y].sum())) for y in np.unique(yr)), flush=True)


CORE = ["live l2=20", "slow all runs", "forest all runs", "linear", "5am", "evening"]
if __name__ == "__main__" and sys.argv[1] == "cascade":
    t, *_ = table(); g, yr = t.good.values.astype(int), t.year.values; M = pickle.load(open(CACHE, "rb"))
    S2 = {"all 12": avg(list(M.values())), "core 6": avg([M[x] for x in CORE]), "without the main model": avg([M[x] for x in ("forest all runs", "linear", "5am", "evening")])}
    for bn in ("live", "live l2=20"):
        print(f"\nMAIN = {bn}"); B, _ = base_calls(M[bn], g, yr); tell("alone", B, g, yr)
        for n, m in S2.items():
            for right in (.8, .85, .9):
                b, s = cascade(M[bn], m, g, yr, right); tell(f"+ {n}, needs {right:.0%}", s, g, yr, b)
        b, s = cascade(M[bn], S2["core 6"], g, yr, .85, veto=False); tell("+ core 6, 85%, no take-backs", s, g, yr, b)
        rng = np.random.default_rng(0); e = []
        for _ in range(200):      # control: a second opinion with the same values, dealt to the wrong days within a year
            q = [np.arange(len(g))]; ix = np.arange(len(g))
            for y in np.unique(yr): w = np.where(yr == y)[0]; ix[w] = rng.permutation(w)
            f = (S2["core 6"][0][ix], {y: v[ix] for y, v in S2["core 6"][1].items()}); b, s = cascade(M[bn], f, g, yr, .85, veto=False)
            u = (b == "orange") & (s != "orange"); e.append((u.sum(), (((s == "green") & (g == 1) | (s == "red") & (g == 0)) & u).sum()))
        e = np.array(e); print("   control, shuffled second opinion: called", e[:, 0].mean().round(1), "right", e[:, 1].mean().round(1))
