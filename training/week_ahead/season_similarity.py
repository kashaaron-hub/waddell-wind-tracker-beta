"""W2, asked for by the owner: should training lean on past seasons that look like this one so far?

For a forecast made in month M of a season, the season so far is described by the average of its one-day-out forecasts from the start of
the season to the end of the month before (ocean wind, pressure pull, inland heat, 925 mb warmth, upper-air height, cloud) and by how
often days came good. Each past season gets the same averages over the same dates, and its days are weighted exp(-strength x distance^2),
distances scaled so the middle season sits at 1. Strength 0 is equal weights. Controls: the same weights handed to the wrong seasons.
    OMP_NUM_THREADS=1 python training/week_ahead/season_similarity.py TABLE
"""
from week_ideas import *  # noqa: F401,F403
LOOK = ["f_gnw_wad", "f_nw_wad", "f_p_sfo_sac", "f_p_off_sac", "f_tx_sac", "f_t925_sac", "f_z_wad", "f_cloud", "good"]
START = {"summer": 4, "winter": 10}


def weights(t, part, s, m, strength, perm=None):
    q = t[(t.part == part) & (t.k == 1)]; o = lambda x: (x - START[part]) % 12; q = q[q.day.dt.month.map(o) < o(m)]; others = [z for z in sorted(t[t.part == part].season.unique()) if z != s]
    if len(q[q.season == s]) < 15 or not strength: return dict.fromkeys(others, 1.)
    A = q.groupby("season")[LOOK].mean(); A = (A - A.mean()) / (A.std() + 1e-9); d = ((A.loc[[z for z in others if z in A.index]] - A.loc[s]) ** 2).mean(axis=1); w = np.exp(-strength * d / d.median()); w = w / w.mean()
    v = [float(w.get(z, 1.)) for z in others]; v = list(np.array(v)[np.random.RandomState(perm).permutation(len(v))]) if perm is not None else v; return dict(zip(others, v))


def one(t, cols, part, k, s, m, strength, perm):
    return job2(t, cols, part, k, s, m, weights(t, part, s, m, strength, perm))


def job2(t, cols, part, k, s, m, w):
    q = t[t.part == part]; te = q[(q.k == k) & (q.season == s) & (q.day.dt.month == m)]; tr = q[(q.season != s) & q.k.between(k - 1, k + 1)]; c = [x for x in cols + ["k"] if tr[x].notna().any()]; sw = tr.season.map(w).values; P = []
    if not len(te): return None
    P.append(logi().fit(tr[c].values, tr.good.values, logisticregression__sample_weight=sw).predict_proba(te[c].values)[:, 1]); P.append(tree().fit(tr[c].values, tr.good.values, sample_weight=sw).predict_proba(te[c].values)[:, 1])
    return pd.DataFrame({"part": part, "k": k, "season": s, "day": te.day.values, "good": te.good.values, "p": np.mean(P, 0)})


if __name__ == "__main__":
    t, C, _, _ = load(sys.argv[1]); keep = list(dict.fromkeys(["part", "k", "season", "day", "good"] + LOOK + C["winter"])); t = t[keep]; KS = (1, 3, 5, 7)
    def run(strength, perm=None): J = [(p, k, s, m) for p in C for k in KS for s in sorted(t[t.part == p].season.unique()) for m in ((5, 6, 7, 8, 9) if p == "summer" else (11, 12, 1, 2, 3))]; return pd.concat(Parallel(4)(delayed(one)(t, C[p], p, k, s, m, strength, perm) for p, k, s, m in J)).reset_index(drop=True)
    print("example, summer 2026 in July:", {k: round(v, 2) for k, v in weights(t, "summer", 2026, 7, 1.).items()}); b = run(0.); report(b, b, "equal weights")
    for g in (.5, 1., 2.): report(run(g), b, f"strength {g}")
    for z in range(3): report(run(1., z), b, f"wrong seasons {z}")
