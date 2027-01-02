"""The average of NDF-2 and the Week model at one day out, looked at properly (after global_members.py).

1. Same policy at several strictness levels, both models, so greens, misses and decided days can be compared like for like.
2. Is the gain real: bootstrap by week, shuffled control (Week chances swapped between days of the same season and month).
The percentage shown, and the five-model average behind it, are in global_five.py.
    OMP_NUM_THREADS=1 python training/global_tradeoff.py
"""
from global_members import *  # noqa: F401,F403
from eddy_track_perturb import shown


def calls(m, g, yr, miss, green):
    r, c = np.zeros(len(g)), np.zeros(len(g))
    for y in np.unique(yr): b = yr != y; r[~b], c[~b] = thresholds(m[1][y][b], g[b], miss, green)
    return np.where(m[0] < r, 0, np.where(m[0] >= c, 2, 1))


def tell(lab, c, g): print(f"{lab:34s} greens {(c==2).sum():3d} right {100*g[c==2].mean():.2f} (wrong {((c==2)&(g==0)).sum()}) | reds {(c==0).sum():3d} good days missed {100*(c[g==1]==0).mean():.2f} ({((c==0)&(g==1)).sum()}) | decided {100*(c!=1).mean():.1f}")


if __name__ == "__main__":
    t, M = pickle.load(open(CACHE2, "rb")); g, yr = t.good.values.astype(int), t.year.values; live, wk = mix([M["plain"], M["vis"]]), M["week"]; new = mix([live, wk]); new3 = mix([live, wk], [.7, .3])
    for miss, green in ((.06, .94), (.055, .945), (.05, .95), (.045, .955), (.04, .96)):
        for lab, m in (("live", live), ("live + week", new), ("live + week 0.3", new3)): tell(f"{lab} @ {miss:.3f}/{green:.3f}", calls(m, g, yr, miss, green), g)
    wid = pd.to_datetime(t.date).dt.strftime("%G%V").values; U = np.unique(wid); ix = [np.where(wid == u)[0] for u in U]; d = ll(new[0], g) - ll(live[0], g)
    bs = [d[np.concatenate([ix[j] for j in np.random.RandomState(i).randint(0, len(U), len(U))])].mean() for i in range(1000)]; print(f"log loss change {d.mean():+.4f}, 95% {np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}")
    key = pd.to_datetime(t.date).dt.strftime("%Y%m").values; S = []
    for s in range(20):
        r = np.random.RandomState(s); p = np.arange(len(g))
        for k in np.unique(key): i = np.where(key == k)[0]; p[i] = r.permutation(i)
        S.append(log_loss(g, mix([live, (wk[0][p], {y: v[p] for y, v in wk[1].items()})])[0]))
    print(f"shuffled Week chances, 20 runs: {min(S):.4f}..{max(S):.4f}")
