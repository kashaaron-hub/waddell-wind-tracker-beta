"""Queue item 37: did the forecaster change their mind overnight? For TODAY's 9 AM call.

The 8-9 PM and 2-3 AM marine forecasts were each tested alone (marine_bench.py). Here only the change between them, for the same afternoon:
northwest wind raised or lowered off Pigeon Point to Point Pinos (PZZ560) and in Monterey Bay (PZZ535), plus whether it moved at all.
First question: is it anything but HRRR's own overnight change, which the model already has? Then the usual test against three random
columns, on the main model (l2 = 1 and 20).
    OMP_NUM_THREADS=1 python training/marine_change.py
"""
from marine_bench import *  # noqa: F401,F403

if __name__ == "__main__":
    t, C, _, _, tr = table(); n, d = calls(HOURS["night"]), calls(HOURS["dawn"]); m = n.merge(d, on="date", suffixes=("_n", "_d")); t = t.merge(m, on="date", how="left"); g, yr = t.good.values.astype(int), t.year.values
    t["ch_nw"], t["ch_bay"] = t.hm_nw_d - t.hm_nw_n, t.hm_bay_nw_d - t.hm_bay_nw_n; t["ch_gust"] = t.hm_gust_d - t.hm_gust_n; N = ["ch_nw", "ch_bay", "ch_gust"]
    print("blank by season", t.ch_nw.isna().groupby(t.year).mean().round(3).to_dict(), "| changed by 5+ kt", t.ch_nw.abs().ge(5).groupby(t.year).mean().round(2).to_dict())
    print("correlation with HRRR's own overnight change", t[tr].corrwith(t.ch_nw).abs().sort_values(ascending=False).head(3).round(2).to_dict())
    H6 = pickle.load(open(CACHE, "rb")); six = avg([H6[x] for x in CORE])[0]; res = g - six; b = pd.cut(t.ch_nw, [-60, -4.9, -.1, .1, 4.9, 60], labels=["down 5+", "down", "same", "up", "up 5+"])
    print(pd.DataFrame({"b": b, "good": g, "ours": six, "miss": res}).groupby("b", observed=True).agg(days=("good", "size"), good=("good", "mean"), ours=("ours", "mean"), se=("miss", lambda s: s.std() / len(s) ** .5)).round(3).to_string())
    S = {"live": t[C], "live + change": t[C + N]}
    for s in range(8): r = np.random.RandomState(s); S[f"random {s}"] = t[C].assign(**{f"_r{i}": r.normal(size=len(t)) for i in range(3)})
    J = [(k, l) for l in (1., 20.) for k in S]; M = Parallel(3)(delayed(member)(S[k].values.astype(float), g, yr, gb(l2_regularization=l)) for k, l in J); R = []
    for (k, l), m in zip(J, M):
        r, c = np.zeros(len(g)), np.zeros(len(g))
        for z in np.unique(yr): q = yr != z; r[~q], c[~q] = thresholds(m[1][z][q], g[q], .06, .94)
        o = score(m[0], g, (r, c), np.ones(len(g), bool)); R.append((l, k, log_loss(g, m[0]), shown(m, g, yr), 100 * o["red_miss"], 100 * o["green_right"], 100 * o["decided"]))
    D = pd.DataFrame(R, columns="l2 model log_loss shown red_miss greens decided".split()); q = D.model.str.startswith("random"); print(D[~q].round(4).to_string(index=False)); print(D[q].drop(columns="model").groupby("l2").agg(["min", "max"]).round(4).T.to_string())
