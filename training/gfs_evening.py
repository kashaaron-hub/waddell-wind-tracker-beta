"""Queue item 21: does the GFS forecast from the day before (no wind fields) help the EVENING model?

The evening model reads HRRR only. Three two-column groups from GFS, each on its own table:
    heat     Sacramento temperature and the Waddell-minus-Sacramento pressure difference, 1-4pm tomorrow
    cloud    low cloud off Waddell and sunshine at SFO, 9am-noon tomorrow
    aloft    850 mb temperature and 500 mb height off Waddell, 1-4pm tomorrow
Each season held out, lines set on the other seasons, against 12 runs of two random columns, on two models (l2 = 1, l2 = 20).
A field blank in some seasons only is refused: that is a year signal, not weather.
    python training/gfs_evening.py build ;  OMP_NUM_THREADS=1 python training/gfs_evening.py score
"""
import sys
from hybrid import *  # noqa: F401,F403
from eddy_track_perturb import shown
from joblib import Parallel, delayed
from sklearn.metrics import log_loss
GROUPS = {"heat": ["gf_sac_t", "gf_press"], "cloud": ["gf_low", "gf_sun"], "aloft": ["gf_t850", "gf_z500"]}


def features(dat="/tmp/dat"):
    x = pd.concat([pd.read_csv(f"{dat}/{y}_gfs_day1.csv") for y in range(2021, 2027)]); x["date"], h = x.time_pt.str[:10], x.time_pt.str[11:13].astype(int)
    P = lambda q, c: q.pivot_table(index="date", columns="point", values=c, aggfunc="mean", dropna=False); am, pm = x[h.between(9, 12)], x[h.between(13, 16)]
    pr = P(pm, "pressure_msl"); need = {"gf_sac_t": P(pm, "temperature_2m")["sac"], "gf_press": pr["waddell_off"] - pr["sac"], "gf_low": P(am, "cloud_cover_low")["waddell_off"], "gf_sun": P(am, "shortwave_radiation")["sfo"]}
    for c, f in (("gf_t850", "temperature_850hPa"), ("gf_z500", "geopotential_height_500hPa")):
        p = P(pm, f); need[c] = p["waddell_off"] if "waddell_off" in p else np.nan
    return pd.DataFrame(need).reset_index()


if __name__ == "__main__":
    t, _, a5, ev, _ = table(); t = t.merge(features(), on="date", how="left"); g, yr = t.good.values.astype(int), t.year.values; base = ev + ["doy"]; ok = {}
    for k, cs in GROUPS.items():
        bl = t[cs].isna().groupby(t.year).mean().max(axis=1); ok[k] = bl.max() < .15; print(k, "share blank by season", bl.round(2).to_dict(), "" if ok[k] else "REFUSED")
        for c in cs:
            if t[c].notna().sum() > 300: print("  ", c, "closest evening inputs", t[ev].corrwith(t[c]).abs().sort_values(ascending=False).head(2).round(2).to_dict(), "good by quarter", t.groupby(pd.qcut(t[c].rank(method="first"), 4), observed=True).good.mean().round(2).tolist())
    if sys.argv[1] == "build": sys.exit()
    sets = {"live inputs": t[base], **{k: t[base + v] for k, v in GROUPS.items() if ok[k]}}
    for s in range(12): r = np.random.RandomState(s); sets[f"random {s}"] = t[base].assign(_a=r.normal(size=len(t)), _b=r.normal(size=len(t)))
    K = [(k, l) for l in (1., 20.) for k in sets]; out = Parallel(n_jobs=4)(delayed(member)(sets[k].values.astype(float), g, yr, gb(l2_regularization=l)) for k, l in K); rows = []
    for (k, l), m in zip(K, out):
        r, c = np.zeros(len(g)), np.zeros(len(g))
        for z in np.unique(yr): a = yr != z; r[~a], c[~a] = thresholds(m[1][z][a], g[a], .06, .94)
        o = score(m[0], g, (r, c), np.ones(len(g), bool)); L = np.array([ll(m[0][yr == z], g[yr == z]).mean() for z in np.unique(yr)])
        if k == "live inputs": L0 = L
        rows.append((l, k, log_loss(g, m[0]), shown(m, g, yr), 100 * o["red_miss"], 100 * o["green_right"], 100 * o["decided"], 100 * o["right"], int((L <= L0).sum())))
    d = pd.DataFrame(rows, columns="l2 group log_loss calibrated red_miss greens decided right seasons_better".split()); q = d.group.str.startswith("random")
    print(d[~q].round(4).to_string(index=False)); print("random columns"); print(d[q].drop(columns="group").groupby("l2").agg(["min", "max"]).round(4).T.to_string())
