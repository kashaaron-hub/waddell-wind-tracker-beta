"""Lead from marine_bench (2027-01-01): days our evening model calls green and the NWS night forecast alone would call red.

Found by looking at one table of nine cells, so it is a LEAD, not a result. This checks that it does not hang on the model used
(three evening models) or on the exact line for the human red (three chances a red may be wrong), and prints what a veto
(green becomes yellow on those days) would do.
    OMP_NUM_THREADS=1 python training/marine_veto.py
"""
from marine_bench import *  # noqa: F401,F403


def nested(ms, g, yr, miss=.06):
    p = np.mean([m[0] for m in ms], axis=0); r, c = np.zeros(len(g)), np.zeros(len(g))
    for z in np.unique(yr): b = yr != z; r[~b], c[~b] = thresholds(np.mean([m[1][z] for m in ms], axis=0)[b], g[b], miss, .94)
    return np.where(p < r, "red", np.where(p >= c, "green", "yellow"))


if __name__ == "__main__":
    t, _, _, ev, _ = table(); t = t.merge(calls(HOURS["night"]), on="date", how="left"); g, yr = t.good.values.astype(int), t.year.values
    plain = [c for c in ev if "_me_" in c]; vis = plain + [c for c in ev if "_vi_" in c]
    hm = member(t[["hm_nw"]].values.astype(float), g, yr, lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression()))
    J = [("all l2=1", ev, 1.), ("all l2=20", ev, 20.), ("plain", plain, 1.), ("vis", vis, 1.)]
    M = dict(zip([j[0] for j in J], Parallel(n_jobs=4)(delayed(member)(t[c + ["doy"]].values.astype(float), g, yr, gb(l2_regularization=l)) for _, c, l in J)))
    for lab, ms in (("all l2=1", [M["all l2=1"]]), ("all l2=20", [M["all l2=20"]]), ("blend (live)", [M["plain"], M["vis"]])):
        o = nested(ms, g, yr); G = o == "green"; print(f"{lab}: {G.sum()} greens, {g[G].mean():.1%} right, {np.mean(o != 'yellow'):.1%} decided")
        for miss in (.04, .06, .08):
            k = G & (nested([hm], g, yr, miss) == "red"); rnd = np.mean([g[np.random.RandomState(i).choice(np.where(G)[0], k.sum(), replace=False)].mean() <= g[k].mean() for i in range(3000)])
            print(f"   human red at {miss:.0%}: {k.sum()} days, {g[k].sum()} good; by season {dict(zip(*np.unique(yr[k], return_counts=True)))}; luck {rnd:.4f}; greens right without them {g[G & ~k].mean():.1%}")
