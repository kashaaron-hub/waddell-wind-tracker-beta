"""W4, second test: AIFS as real inputs. The shipping recipe trained on the 2024 to 2026 seasons only, with and without AIFS, each season held out,
then both averaged with the chance that ships (which learned from all six seasons).
    OMP_NUM_THREADS=1 python aifs_full.py TABLE HELD_OUT AIFS.csv"""
from spread_test import *  # noqa: F401,F403
from aifs_test import ll as LL
from sklearn.metrics import roc_auc_score  # noqa: F401

if __name__ == "__main__":
    t, C, _, _ = load(sys.argv[1]); a = pd.read_csv(sys.argv[3], parse_dates=["run"])
    for p in ("wad", "bod", "sur"): a[f"a_{p}"] = -(a[f"10v_{p}"] - a[f"10u_{p}"]) * 2.23694 / 2 ** .5
    a["a_925"] = -(a.v925_wad - a.u925_wad) * 2.23694 / 2 ** .5; a["a_grad"] = (a.msl_sfo - a.msl_sac) / 100; a["a_ns"] = (a.msl_acv - a.msl_mry) / 100; a["a_t850"] = a.t850_wad - 273.15; A = [c for c in a if c.startswith("a_")]
    t = t.merge(a[["run", "k"] + A], on=["run", "k"]).dropna(subset=A).reset_index(drop=True); r = np.random.RandomState(0); Z = ["z" + c for c in A]
    for _, i in t.groupby(["part", "k"]).groups.items(): t.loc[i, Z] = t.loc[r.permutation(i), A].values
    h = pd.read_pickle(sys.argv[2]); h = h[h.full]; h["day"] = pd.to_datetime(h.day); K = ["part", "k", "day"]
    def runs(add):
        D = lambda p: dict(kinds=(logi, tree, forest60), pool=True) if p == "summer" else dict(kinds=(logi, tree)); return pd.concat(Parallel(4)(delayed(job)(t[["part", "k", "season", "day", "good"] + C[p] + add], C[p] + add, p, k, z, **D(p)) for p in C for k in range(1, 8) for z in sorted(t[t.part == p].season.unique())))
    x = h[K + ["season", "good", "p"]].rename(columns={"p": "ships"})
    for n, c in (("three", []), ("aifs", A), ("shuf", Z)): x = x.merge(runs(c)[K + ["p"]].rename(columns={"p": n}), on=K)
    x["ships + three"] = (x.ships + x.three) / 2; x["ships + aifs"] = (x.ships + x.aifs) / 2; x["ships + shuf"] = (x.ships + x.shuf) / 2
    for part, q in x.groupby("part"):
        for n in ("ships", "ships + aifs"): z = q[q.k > 1]; o, G = z[n] >= .5, z.good == 1; print("   days 2 to 7,", n, "greens", int(o.sum()), "wrong", int((o & ~G).sum()), "missed", int((~o & G).sum()), "right by day", [round(100 * ((v[n] >= .5) == (v.good == 1)).mean()) for _, v in z.groupby("k")])
        g = q.good.values; W = pd.to_datetime(q.day).dt.strftime("%G%V").values; U = np.unique(W); ix = [np.where(W == u)[0] for u in U]; print("\n", part, len(q))
        for n, b in (("ships", "ships"), ("three", "ships"), ("aifs", "three"), ("shuf", "three"), ("ships + three", "ships"), ("ships + aifs", "ships"), ("ships + aifs", "ships + three"), ("ships + shuf", "ships")):
            o = q[n].values; l = LL(o, g); d = l - LL(q[b].values, g); bs = [d[np.concatenate([ix[j] for j in np.random.RandomState(i).randint(0, len(U), len(U))])].mean() for i in range(500)]
            print(f"  {n:13s} {l.mean():.4f} vs {b:13s} {d.mean():+.4f} ({np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}) by k " + " ".join(f"{l[q.k == k].mean():.3f}" for k in range(1, 8)) + " seasons " + " ".join(f"{d[(q.season == s).values].mean():+.3f}" for s in sorted(q.season.unique())) + f" | false greens {int(((o >= .5) & (g == 0)).sum())} missed {int(((o < .5) & (g == 1)).sum())} | sure greens (70%+) {int((o >= .7).sum())} right {g[o >= .7].mean():.3f}")
