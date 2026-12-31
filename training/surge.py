"""Queue item 31: the southerly surge as its own pattern, not one eddy flag.

The guide's story: heat and offshore wind the day before, then cool southerly air running up the coast for a day or more.
Three two-column groups, one per table, built only from what is known at 9am:
    setup    yesterday 9am wind from the land at 925 mb off Waddell, and how much 925 mb cooled since then
    spread   hours of southerly wind in the last 24 at Monterey airport, and at Half Moon Bay (the surge moves north)
    press    sea-level pressure, Point Conception minus Eureka, and its change since yesterday (a surge follows a reversal)
Scored like eddy_track.py, against its saved random runs (same table, same baseline), and on the steadier l2 = 20 model.
    python training/surge.py build ;  OMP_NUM_THREADS=1 python training/surge.py score
"""
from eddy_track import *  # noqa: F401,F403
GROUPS = {"setup": ["sg_off_yday", "sg_cool24"], "spread": ["sg_mry_hours", "sg_hmb_hours"], "press": ["sg_alongp", "sg_alongp_24"]}


def south_hours(st, dat="/tmp/dat"):
    """Share of the last 24 hours (9am to 9am PT) with wind of 3 kt or more from 110 to 230 degrees, in hours. NaN under 12 reported hours."""
    x = pd.concat([pd.read_csv(f"{dat}/{y}_{st}.csv", usecols=["valid", "sknt", "drct"]) for y in range(2021, 2027)])
    t = pd.to_datetime(x.valid).dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles"); s, d = pd.to_numeric(x.sknt, errors="coerce"), pd.to_numeric(x.drct, errors="coerce")
    x = pd.DataFrame({"hr": t.dt.tz_localize(None).dt.floor("h"), "S": np.where(s.isna(), np.nan, (s >= 3) & d.between(110, 230))}).dropna().groupby("hr").S.mean()
    x = x.reset_index(); x["date"] = (x.hr + pd.Timedelta(hours=15)).dt.strftime("%Y-%m-%d")        # 9am onward belongs to the next morning's call
    g = x.groupby("date").S; return (g.mean() * 24).where(g.size() >= 12)


def features(dat="/tmp/dat"):
    x = pd.concat([pd.read_csv(f"{dat}/{y}_hrrr_wide.csv") for y in range(2021, 2027)]); x = x[(x["kind"] == "anl9") & (x.level_mb == 925)]
    P = {c: x.pivot_table(index="date", columns="point", values=c) for c in ("u_kt", "t_f", "mslp_mb")}
    for c in P: P[c].index = pd.to_datetime(P[c].index)
    day = P["u_kt"].index; y = day - pd.Timedelta(days=1); prev = lambda s: s.reindex(y).values; ap = P["mslp_mb"].conception - P["mslp_mb"].eureka
    f = pd.DataFrame({"date": day.strftime("%Y-%m-%d"), "sg_off_yday": -prev(P["u_kt"].waddell_off), "sg_cool24": prev(P["t_f"].waddell_off) - P["t_f"].waddell_off.values, "sg_alongp": ap.values, "sg_alongp_24": ap.values - prev(ap)})
    for c, st in (("sg_mry_hours", "KMRY"), ("sg_hmb_hours", "KHAF")): f[c] = f.date.map(south_hours(st, dat))
    return f


if __name__ == "__main__":
    t, C = load(); g, yr = t.good.values.astype(int), t.year.values; f = t.merge(features(), on="date", how="left"); assert len(f) == len(t); T = S.day_types(f)
    if sys.argv[1] == "build":
        for grp, cs in GROUPS.items():
            for c in cs:
                r = f[C].corrwith(f[c]).abs().sort_values(ascending=False); q = pd.qcut(f[c].rank(method="first"), 4); e = T["eddy days"]
                print(f"{c:13s} blank {f[c].isna().groupby(f.year).sum().tolist()}  closest {r.head(2).round(2).to_dict()}  good by quarter {f.groupby(q, observed=True).good.mean().round(2).tolist()}  eddy days only {f[e].groupby(pd.qcut(f[e][c].rank(method='first'), 4), observed=True).good.mean().round(2).tolist()}")
        sys.exit()
    from joblib import Parallel, delayed
    from sklearn.metrics import log_loss
    from hybrid import gb, member
    from eddy_track_perturb import shown
    sets = {"live": C, **{k: C + v for k, v in GROUPS.items()}}; K = [(k, l) for l in (1., 20.) for k in sets]
    out = dict(zip(K, Parallel(n_jobs=4)(delayed(member)(f[sets[k]].values.astype(float), g, yr, gb(l2_regularization=l)) for k, l in K))); rows = []
    for (k, l), m in out.items():
        r, c = np.zeros(len(g)), np.zeros(len(g))
        for z in np.unique(yr): a = yr != z; r[~a], c[~a] = S.thresholds(m[1][z][a], g[a], .06, .94)
        o, e = (S.score(m[0], g, (r, c), q) for q in (np.ones(len(g), bool), T["eddy days"]))
        if k == "live": base = (m[0] < r, m[0] >= c, m[0])
        L = hard_day_ledger(g, base[0], base[1], m[0] < r, m[0] >= c); held = sum(((m[0][yr == z] >= .5) == g[yr == z]).mean() >= ((base[2][yr == z] >= .5) == g[yr == z]).mean() - 1e-9 for z in np.unique(yr))
        rows.append((f"l2={l:.0f}", k, log_loss(g, m[0]), shown(m, g, yr), 100 * o["red_miss"], 100 * o["green_right"], 100 * o["decided"], 100 * o["right"], held, 100 * e["red_miss"], L["fixed_missed"], L["fixed_wrong"], L["net"]))
    print(pd.DataFrame(rows, columns="model group log_loss calibrated red_miss greens decided right seasons_held eddy_red_miss fixed_missed fixed_wrong net".split()).round(4).to_string(index=False))
