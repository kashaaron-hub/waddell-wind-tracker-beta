"""Ideas for the Week forecast, each against the live recipe, each season held out, scored by day out. First run 2027-01-02.

  pooled      train each day out on its neighbours' rows too (one more and one fewer day out), with the day out as an input
  earlier     add what yesterday's and the day before's runs said about the same day (steady or jumping), 8 columns
  around      add the same run's wind for the day before and after (a front or a windy spell that arrives a day early or late), 6 columns
  forest      a third model kind in the average
  lagged avg  average today's chance with the chance yesterday's run gave the same day
  random 8    eight random columns, the control for `earlier` and `around`
    OMP_NUM_THREADS=1 python training/week_ahead/week_ideas.py TABLE OUT.pkl
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier as HC
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEY = ["f_nw_wad", "f_gnw_wad", "f_p_sfo_sac", "e_wad"]


def logi(): return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), LogisticRegression(C=.03, max_iter=500))
def tree(): return HC(max_depth=3, learning_rate=.04, max_iter=120, l2_regularization=5, min_samples_leaf=30, random_state=0)
def forest(): return make_pipeline(SimpleImputer(keep_empty_features=True), ExtraTreesClassifier(300, min_samples_leaf=5, max_features=.3, n_jobs=1, random_state=0))


def load(path):
    t = pd.read_pickle(path); t["run"], t["day"] = pd.to_datetime(t.run), pd.to_datetime(t.day); W = [c for c in t if c[:2] in ("f_", "d_")] + ["s1", "c1"]; E = [c for c in t if c[:2] == "e_"]
    for n in (1, 2):                                                                 # the run n days earlier, same target day
        p = t[["day", "k"] + KEY].copy(); p["k"] -= n; t = t.merge(p.rename(columns={c: f"l{n}_{c}" for c in KEY}), on=["day", "k"], how="left")
    for n in (-1, 1):                                                                # the same run, the day before or after
        p = t[["run", "k"] + KEY[:2] + KEY[3:]].copy(); p["k"] -= n; t = t.merge(p.rename(columns={c: f"n{n}_{c}" for c in KEY}), on=["run", "k"], how="left")
    C = {"summer": [c for c in W if c not in ("f_ns", "f_ew")] + E, "winter": W + E}
    return t, C, [c for c in t if c[:3] in ("l1_", "l2_")], [c for c in t if c.startswith(("n-1_", "n1_"))]


def job(t, cols, part, k, s, kinds, pool=False, w=None):
    q = t[t.part == part]; te = q[(q.k == k) & (q.season == s)]; tr = q[(q.season != s) & (q.k.between(k - 1, k + 1) if pool else q.k == k)]; c = [x for x in cols + (["k"] if pool else []) if tr[x].notna().any()]
    out = []
    for mk in kinds:
        m = mk(); sw = None if w is None else tr.season.map(w[s]).values; a = {} if sw is None else ({"logisticregression__sample_weight": sw} if hasattr(m, "steps") and "logisticregression" in m.named_steps else {"sample_weight": sw})
        out.append(m.fit(tr[c].values, tr.good.values, **a).predict_proba(te[c].values)[:, 1])
    return pd.DataFrame({"part": part, "k": k, "season": s, "day": te.day.values, "good": te.good.values, "p": np.mean(out, 0), "last": out[-1]})


def lossy(y, p): p = np.clip(p, .01, .99); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def report(R, base, lab, parts=("summer", "winter")):
    for part in parts:
        a, b = base[base.part == part], R[R.part == part]; j = a.merge(b, on=["part", "k", "season", "day", "good"], suffixes=("_a", "_b")); j["d"] = lossy(j.good, j.p_b) - lossy(j.good, j.p_a); S = j.groupby("season").d.mean()
        L = j.assign(l=lossy(j.good, j.p_b)).groupby("k").l.mean(); wk = j.day.dt.strftime("%G%V"); G = j.groupby(wk).d.agg(["sum", "size"]); r = np.random.RandomState(0); bs = [(lambda g: g["sum"].sum() / g["size"].sum())(G.iloc[r.randint(0, len(G), len(G))]) for _ in range(500)]
        print(f"{lab:16s} {part}: " + " ".join(f"{x:.3f}" for x in L) + f" | change {j.d.mean():+.4f} (95% {np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}), days 2-7 {j.d[j.k > 1].mean():+.4f}, better in {(S < 0).sum()} of {len(S)} | right " + " ".join(f"{100*x:.0f}" for x in j.assign(r=(j.p_b >= .5) == j.good).groupby("k").r.mean()), flush=True)


if __name__ == "__main__":
    t, C, LAG, NB = load(sys.argv[1]); rng = np.random.RandomState(0); RND = [f"z{i}" for i in range(8)]; t[RND] = rng.normal(size=(len(t), 8)); two = (logi, tree)
    runs = lambda add, kinds=two, **kw: pd.concat(Parallel(4)(delayed(job)(t[["part", "k", "season", "day", "good"] + [c for c in dict.fromkeys(C[p] + add) if c != "k"]], C[p] + add, p, k, s, kinds, **kw) for p in C for k in range(1, 8) for s in sorted(t[t.part == p].season.unique()))).reset_index(drop=True)
    R = {"live": runs([])}; report(R["live"], R["live"], "live")
    for n, a, kw in (("pooled", [], dict(pool=True)), ("earlier", LAG, {}), ("around", NB, {}), ("random 8", RND, {}), ("forest", [], dict(kinds=(logi, tree, forest)))): R[n] = runs(a, **kw); report(R[n], R["live"], n)
    b = R["live"]; p = b[["day", "k", "p"]].copy(); p["k"] -= 1
    for w in (.25, .4): x = b.merge(p.rename(columns={"p": "q"}), on=["day", "k"], how="left"); x["p"] = np.where(x.q.notna(), (1 - w) * x.p + w * x.q, x.p); R[f"lagged avg {w}"] = x.drop(columns="q"); report(R[f"lagged avg {w}"], b, f"lagged avg {w}")
    pd.to_pickle(R, sys.argv[2])
