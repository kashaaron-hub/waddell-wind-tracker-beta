"""The user's idea (2026-12-22): double-check only the days not called green, let new data upgrade them, ignore any red it suggests.

Two upgrades, lines learned on the other seasons: yellow -> green where at least 90% of past picks were good, and
red -> yellow where at least 40% were. Compared with the same data slid to the wrong dates; ALL groups' best slid result
is the bar, because the best of many tries looks good by luck.
    python training/green_only.py"""
from residual_test import *  # noqa
from joblib import Parallel, delayed


def upstream():
    out = {}
    for b in ("46013", "46014"):
        x = pd.concat([pd.read_csv(f"{DAT}/{y}_up_{b}.csv") for y in range(2021, 2027)]); v = pd.to_datetime(x.observed_at, utc=True, format="mixed").dt.tz_convert("America/Los_Angeles")
        x["date"], x["h"] = v.dt.strftime("%Y-%m-%d"), v.dt.hour + v.dt.minute / 60; x["nw"] = x.speed_kt * np.cos(np.radians(x.direction_deg - 315))
        m = lambda a, c: x[(x.h >= a) & (x.h < c)].groupby("date").nw.mean()
        out[b] = m(7, 9.1); out[b + "_rise"] = m(7, 9.1) - m(3, 5.1)
    return {"Bodega and Pt Arena buoys": pd.DataFrame(out)}


def rescue(X, z, y, yr, red, yel):
    """-> (yellow->green picks, right, red->yellow picks, good)"""
    r = [0, 0, 0, 0]; A = np.hstack([z, X]); pick = np.zeros(len(y), int)
    for sub, need, floor, i in ((yel, .9, 6, 0), (red, .4, 6, 2)):
        ix = np.where(sub)[0]
        for k in np.unique(yr):
            a, b = ix[yr[ix] != k], ix[yr[ix] == k]
            q = np.zeros(len(a))                                     # inner held-out scores choose the line
            for j in np.unique(yr[a]): u = yr[a] != j; q[~u] = lr().fit(A[a[u]], y[a[u]]).predict_proba(A[a[~u]])[:, 1]
            o = np.argsort(-q); c = np.cumsum(y[a][o]) / np.arange(1, len(o) + 1); ok = np.where((c >= need) & (np.arange(1, len(o) + 1) >= floor))[0]
            if not len(ok): continue
            p = lr().fit(A[a], y[a]).predict_proba(A[b])[:, 1] >= q[o][ok[-1]]
            r[i] += int(p.sum()); r[i + 1] += int(y[b][p].sum()); pick[b[p]] = 1 + i
    return r, pick


gain = lambda r: (r[1] - 9 * (r[0] - r[1]) if r[0] else 0, r[3] - .67 * (r[2] - r[3]))       # good picks, less what a bad one costs at the bar
if __name__ == "__main__":
    t = table()[0]; M = pickle.load(open(CACHE, "rb")); b = avg([M[x] for x in CORE])[0]; z = np.log(b / (1 - b))[:, None]; y, yr = t.good.values.astype(int), t.year.values
    s = pd.read_pickle("/tmp/ml/hybrid_status.pkl"); st = s.assign(date=s.date.astype(str)).set_index("date").status.reindex(t.date).values; red, yel = st == "red", st == "orange"
    G = {**wide(), **late(), **{k: v for k, v in fog().items() if "11:30" in k}, **upstream()}
    G["everything together"] = pd.concat([v.reindex(t.date).set_axis([f"{k}{c}" for c in v], axis=1) for k, v in G.items()], axis=1)
    G = {k: v.reindex(t.date).values.astype(float) for k, v in G.items()}
    print(f"yellow {yel.sum()} ({y[yel].sum()} good), red {red.sum()} ({y[red].sum()} good)"); print("no new data", rescue(z * 0, z, y, yr, red, yel)[0])
    N = 40; best = np.full((N, 2), -9e9)
    for k, X in G.items():
        r, pick = rescue(X, z, y, yr, red, yel); rng = np.random.default_rng(3); q = Parallel(n_jobs=2)(delayed(rescue)(slide(X, yr, np.random.default_rng(i)), z, y, yr, red, yel) for i in range(N)); g = np.array([gain(a[0]) for a in q]); best = np.maximum(best, g)
        print(f"{k:36s} yellow->green {r[0]:2d}, {r[1]:2d} right | red->yellow {r[2]:2d}, {r[3]:2d} good | gains {gain(r)[0]:+.0f}, {gain(r)[1]:+.1f} | beats {100*(g[:,0]<gain(r)[0]).mean():.0f}%, {100*(g[:,1]<gain(r)[1]).mean():.0f}% of slid", flush=True)
    print("best-of-all slid (95th pct):", np.percentile(best, 95, axis=0).round(1), "median", np.median(best, axis=0).round(1))
