"""Does the one gate that beat the knob ("last night's model is doubtful") survive being rebuilt from the same inputs?

Same question, five differently built last-night models, and the average gate with one member left out at a time.
The knob is counted kindly here: every bad green it reaches before the NEXT good one is lost.
    python training/two_tier_perturb.py       (after hybrid.py members; about a minute)
"""
from joblib import Parallel, delayed
from two_tier import *  # noqa: F401,F403


def knob(mar, bad, lost):
    z = np.sort(mar[~bad]); return int((bad & (mar < (z[lost] if lost < len(z) else np.inf))).sum())


if __name__ == "__main__":
    t, C, a5, ev, tr = table(); g, yr = t.good.values.astype(int), t.year.values; M = pickle.load(open(CACHE, "rb")); X = t[ev + ["doy"]].values.astype(float)
    ed = ((t.KHAF_south > .5) | (t["46042_nw"] < 0)).values; _, inn = base_calls(M["live"], g, yr); ig = {y: (inn[y] == "green") & ~ed for y in np.unique(yr)}
    G = shipped(M, g, yr, ed) == "green"; bad = g[G] == 0; mar = margin(M["live"], g, yr)[G]
    noextra = [i for i, c in enumerate(ev + ["doy"]) if "_mx_" not in c]
    mk = {"as tested": None, "l2 = 20": (X, gb(l2_regularization=20.)), "slow": (X, gb(learning_rate=.02, max_iter=400, max_leaf_nodes=8, l2_regularization=10., max_features=.3, random_state=0)),
          "wind and pressure only": (X[:, noextra], gb()), "forest": (X, forest()), "linear": (X, lambda: linear())}
    got = Parallel(n_jobs=4)(delayed(member)(v[0], g, yr, v[1]) for k, v in mk.items() if v); V = dict(zip([k for k in mk if mk[k]], got)); V["as tested"] = M["evening"]
    P = {f"last night, {k}": V[k] for k in mk}
    for drop in [None] + MEM: P[f"average of others, {'all' if drop is None else 'no ' + drop}"] = avg([M[x] for x in MEM if x != drop])
    qs = np.arange(.02, .121, .01); print("good lost / bad removed / knob, dial 2%..12%")
    for n, m in P.items():
        r = []
        for q in qs:
            v = np.zeros(len(g), bool)
            for y in np.unique(yr): v[yr == y] = m[0][yr == y] < np.quantile(m[1][y][(yr != y) & ig[y]], q)
            v = v[G]; l = int((v & ~bad).sum()); r.append((l, int((v & bad).sum()), knob(mar, bad, l)))
        print(f"{n:38s} AUC {roc_auc_score(bad, -m[0][G]):.2f}  " + " ".join("%d/%d/%d" % x for x in r) + f"   mean gain {np.mean([b - k for _, b, k in r]):+.1f}")
