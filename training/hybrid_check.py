"""Stress the 9am second opinion, the shown chance, and the never-green-on-eddy rule. python training/hybrid_check.py"""
import pickle
from hybrid import *  # noqa: F401,F403
from sklearn.isotonic import IsotonicRegression
t, C, a5, ev, tr = table(); g, yr = t.good.values.astype(int), t.year.values; M = pickle.load(open(CACHE, "rb"))
ed = ((t.KHAF_south > .5) | (t["46042_nw"] < 0)).values; SEC = ["forest all runs", "linear", "5am", "evening"]
print("second opinion, 85%:")
for lab, ms, fl in [("all four", SEC, 8)] + [("without " + x, [y for y in SEC if y != x], 8) for x in SEC] + [("floor 5", SEC, 5), ("floor 12", SEC, 12)]:
    B, s = cascade(M["live"], avg([M[x] for x in ms]), g, yr, .85, fl); tell(lab, s, g, yr, B)
X = t[C + a5 + ev + tr].values.astype(float)
for sd in (1, 2): M[f"f{sd}"] = member(X, g, yr, forest(sd)); B, s = cascade(M["live"], avg([M[f"f{sd}"]] + [M[x] for x in SEC[1:]]), g, yr); tell(f"forest seed {sd}", s, g, yr, B)
def shown(m):
    q = np.zeros(len(g))
    for y in np.unique(yr): k = yr != y; q[~k] = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.99).fit(m[1][y][k], g[k]).predict(m[0][~k])
    return q
core = avg([M[x] for x in CORE]); B, s = cascade(M["live"], avg([M[x] for x in SEC]), g, yr)
for lab, m in (("live", M["live"]), ("core 6 average", core), ("everything", avg([M[x] for x in M if not x.startswith("f1") and not x.startswith("f2")]))): print("shown chance, log loss:", lab, round(ll(shown(m), g).mean(), 4))
q = shown(core); print("core-6 chance by call:", {k: [int(v) for v in np.percentile(100 * q[s == k], [1, 5, 50, 95, 99])] for k in ("red", "orange", "green")})
print("\neddy mornings:", ed.sum(), "good", g[ed].mean().round(3)); S, _ = base_calls(avg([M[x] for x in SEC]), g, yr)
print(pd.crosstab(pd.Series(B[ed], name="main"), pd.Series(S[ed], name="second"), values=g[ed], aggfunc=["size", "sum"]).fillna(0).astype(int))
z = lambda a: np.where(ed & (a == "green"), "orange", a); tell("rule kept: main alone", z(B), g, yr); tell("rule kept: with second opinion", z(s), g, yr, z(B)); tell("rule dropped: with second opinion", s, g, yr)
both = np.where(ed & (s == "green") & (S != "green"), "orange", s); tell("eddy green only if both say green", both, g, yr); m = ed & (both == "green"); print("   eddy greens", m.sum(), "right", g[m].sum(), {int(y): f"{g[m&(yr==y)].sum()}/{(m&(yr==y)).sum()}" for y in np.unique(yr)})
