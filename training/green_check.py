"""Green-only double check with the averaged chance we already show (no new data). Fully nested.

Yellow days only, never on an eddy morning, never makes a red. The line for each season is learned from the other five,
using inner held-out averages (models that never saw the season being called OR the season being scored).
    python training/green_check.py"""
from residual_test import *  # noqa
from hybrid import base_calls

t = table()[0]; y, yr = t.good.values.astype(int), t.year.values; M = pickle.load(open(CACHE, "rb"))
s = pd.read_pickle("/tmp/ml/hybrid_status.pkl"); s = s.assign(date=s.date.astype(str)).set_index("date").reindex(t.date); st, m1 = s.status.values, s.main.values
ed = ((t.KHAF_south > .5) | (t["46042_nw"] < 0)).values; _, inn = base_calls(M["live"], y, yr)


def line(p, g, need, floor):
    o = np.argsort(-p); c = np.cumsum(g[o]) / np.arange(1, len(o) + 1); ok = np.where((c >= need) & (np.arange(1, len(o) + 1) >= floor))[0]
    return p[o][ok[-1]] if len(ok) else 9


def run(members, need=.9, floor=8, rng=None):
    a = avg([M[x] for x in members]); pick = np.zeros(len(y), bool); L = {}; o = a[0].copy()
    if rng is not None:                                     # control: the double check knows nothing about THIS yellow day
        for k in np.unique(yr): i = np.where((yr == k) & (st == "orange") & ~ed)[0]; o[i] = o[rng.permutation(i)]
    for k in np.unique(yr):
        h = (yr != k) & (inn[k] == "orange") & ~ed; L[k] = line(a[1][k][h], y[h], need, floor)
        pick |= (yr == k) & (st == "orange") & ~ed & (o >= L[k])
    return pick, L


def rep(lab, pk):
    f = np.where(pk, "green", st); g = f == "green"; per = " ".join(f"{k%100}:{y[pk&(yr==k)].sum()}/{(pk&(yr==k)).sum()}" for k in np.unique(yr))
    print(f"{lab:44s} new greens {pk.sum():2d}, right {y[pk].sum():2d} | all greens {g.sum()} right {100*y[g].mean():.1f}% | decided {100*(f!='orange').mean():.1f}% | good days green {100*g[y==1].mean():.1f}% | {per}")


if __name__ == "__main__":
    rep("now (live)", np.zeros(len(y), bool)); print("yellow, not eddy:", ((st == "orange") & ~ed).sum(), "good", y[(st == "orange") & ~ed].sum())
    for need in (.8, .85, .9, .94):
        for fl in (6, 8, 12): rep(f"core 6, at least {need}, {fl}+ days", run(CORE, need, fl)[0])
    for n in range(len(CORE)): rep(f"without {CORE[n]}", run(CORE[:n] + CORE[n+1:])[0])
    for n in CORE: rep(f"only {n}", run([n])[0])
    print({int(k): round(float(v), 3) for k, v in run(CORE)[1].items()})
    c = [run(CORE, rng=np.random.default_rng(i))[0] for i in range(200)]; print("control (chances shuffled among the yellow days): right", round(100 * np.mean([y[p].mean() for p in c if p.any()]), 1), "%, 95th pct", round(100 * np.percentile([y[p].mean() for p in c if p.any()], 95), 1))
