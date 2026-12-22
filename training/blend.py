"""Can the new inputs be used only when they help, without a hard rule?

Members share the live recipe and differ by one input group. Three ways to combine them:
  all-in   one model holding every group (the trees decide when to use each)
  average  mean of the members' chances
  gate     a small learned weighting that also sees the day's conditions
Everything is nested: for each held-out year, cutoffs and gate weights come from predictions made
inside the other five. CONTROL: averaging any refits helps on its own, so the same average is run with
members given random columns. A blend only counts if it beats that.

    python training/blend.py 9am | ndf2 | early
"""
import os, sys, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wx_groups as W  # noqa: E402
from wx_groups import ND, ll, load, fcst13  # noqa: E402
from input_value_map import conditions  # noqa: E402
from scoreboard import BAND, NOT_LIVE, PARAMS, base_features, score, thresholds  # noqa: E402

mode = sys.argv[1]; NN = int(os.environ.get("NOISE", 6))
nine = pd.read_pickle("/tmp/ml/f9_live.pkl"); nine = nine[pd.to_datetime(nine.date).dt.month.between(4, 9)].reset_index(drop=True); nine["date"] = nine.date.astype(str)
eve = pd.read_pickle("/tmp/ml/eve.pkl").reset_index(drop=True); eve["date"] = eve.date.astype(str)
if mode == "9am":
    t, C, x, grp = nine, base_features(nine, exclude=NOT_LIVE + BAND), load("/tmp/datx", "lag2_hrrr_x", "run9"), ["pbl", "solar", "vis"]
elif mode == "ndf2":
    t, C, x, grp = eve, ND._bundle()["variants"]["hrrr"]["columns"], load("/tmp/datx", "_hrrr_x", "eve"), ["vis", "pbl", "solar"]
else:      # before 9am: last night's forecast refreshed with the 5am run, no station readings
    x = load("/tmp/datx", "lag4_hrrr_x", "run9"); b = fcst13(x); t = eve.merge(b, on="date", how="left")
    C, grp = ["doy"] + [c for c in b.columns if c != "date"], ["vis", "pbl", "solar"]
G = {}
for n in grp:
    b = W.group_cols(x, n); G[n] = [c for c in b.columns if c != "date"]; t = t.merge(b, on="date", how="left")
rng = np.random.default_rng(7)
for i in range(NN):
    for j in range(3): t[f"rnd{i}_{j}"] = rng.normal(size=len(t))
g = t.good.values.astype(int); yrs = t.year.values; Y = np.unique(yrs); one = np.ones(len(t), bool)


def member(cols):
    o = np.zeros(len(t)); inn = {}
    for y in Y:
        tr = yrs != y; o[~tr] = H(**PARAMS).fit(t.loc[tr, cols], g[tr]).predict_proba(t.loc[~tr, cols])[:, 1]
        p = np.full(len(t), np.nan)
        for y2 in Y[Y != y]:
            a, b = tr & (yrs != y2), yrs == y2; p[b] = H(**PARAMS).fit(t.loc[a, cols], g[a]).predict_proba(t.loc[b, cols])[:, 1]
        inn[y] = p
    return o, inn


def avg(ms): return np.mean([m[0] for m in ms], 0), {y: np.mean([m[1][y] for m in ms], 0) for y in Y}


def rep(lab, m):
    r, gr = np.zeros(len(t)), np.zeros(len(t))
    for y in Y:
        tr = yrs != y; r[~tr], gr[~tr] = thresholds(m[1][y][tr], g[tr], .06, .94)
    s = score(m[0], g, (r, gr), one); l = ll(m[0], g)
    print(f"{lab:30s} ll {l.mean():.4f} red_miss {100*s['red_miss']:.1f} green_right {100*s['green_right']:.1f} decided {100*s['decided']:.1f} right {100*s['right']:.1f} yrs " + " ".join(f"{l[yrs==y].mean():.3f}" for y in Y), flush=True)
    return l, s


M = {"base": member(C)}
print(mode, len(t), "days", len(C), "inputs", flush=True); L = {"base": rep("base", M["base"])[0]}
for n in grp: M[n] = member(C + G[n]); L[n] = rep("+ " + n, M[n])[0]
M["all"] = member(C + sum(G.values(), [])); L["all"] = rep("all-in (one model)", M["all"])[0]
N = [member(C + [f"rnd{i}_{j}" for j in range(3)]) for i in range(NN)]
nl = np.array([ll(m[0], g) for m in N]); print("random-column members ll", nl.mean(1).round(4), flush=True)
pairs = [[n] for n in grp] + [grp[:2], grp]
for q in pairs: rep("average base+" + "+".join(q), avg([M["base"]] + [M[k] for k in q]))
rep("average base+" + "+".join(grp) + "+all", avg([M["base"], M["all"]] + [M[k] for k in grp]))
for k in (1, 2, 3):
    cs = [rep(f"   control: base+{k} random #{s}", avg([M["base"]] + [N[(s + z) % NN] for z in range(k)])) for s in range(0, NN, 2)]
# learned gate
CO = conditions(t) if mode == "9am" else {"summer": pd.to_datetime(t.date).dt.dayofyear.values >= 167}
names = ["base"] + grp; lo = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
Z = np.column_stack([v.astype(float) for k, v in CO.items() if k != "all"])
def feat(P):
    q = np.column_stack([lo(p) for p in P]); return np.column_stack([q, Z] + [(q[:, [i]] - q[:, [0]]) * Z for i in range(1, q.shape[1])])
o, inn = np.zeros(len(t)), {}
for y in Y:
    tr = yrs != y; Fi = feat([np.nan_to_num(M[n][1][y], nan=.5) for n in names]); mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.02, max_iter=2000))
    Fo = feat([M[n][0] for n in names]); o[~tr] = mk().fit(Fi[tr], g[tr]).predict_proba(Fo[~tr])[:, 1]; p = np.full(len(t), np.nan)
    for y2 in Y[Y != y]: a, b = tr & (yrs != y2), yrs == y2; p[b] = mk().fit(Fi[a], g[a]).predict_proba(Fi[b])[:, 1]
    inn[y] = p
rep("learned gate", (o, inn))
if mode == "9am":
    print("\nchange in log loss by condition (negative = helps); [noise min]")
    print(pd.DataFrame({n: {c: round(float((L[n] - L["base"])[m].mean()), 3) for c, m in CO.items()} for n in grp}
                       | {"noise min": {c: round(float((nl - L["base"])[:, m].mean(1).min()), 3) for c, m in CO.items()}, "noise max": {c: round(float((nl - L["base"])[:, m].mean(1).max()), 3) for c, m in CO.items()}}).to_string())
