"""W5: does the disagreement between GEFS members help the Week chance? Against the recipe that ships from 2027-01-02.

Columns: spread of the along-coast wind at Waddell and Bodega, of the pressure at Waddell, and the average northwest wind divided by its
spread. Control: the same columns shuffled within the day out.
    OMP_NUM_THREADS=1 python spread_test.py TABLE SPREAD.csv
"""
from week_ideas import *  # noqa: F401,F403
def forest60(): return make_pipeline(SimpleImputer(keep_empty_features=True), ExtraTreesClassifier(60, min_samples_leaf=5, max_features=.3, n_jobs=1, random_state=0))


if __name__ == "__main__":
    t, C, _, _ = load(sys.argv[1]); s = pd.read_csv(sys.argv[2], parse_dates=["run"]); t = t.merge(s, on=["run", "k"], how="left")
    for p in ("wad", "bod"): t[f"sp_{p}"] = np.hypot(t[f"u_{p}"], t[f"v_{p}"]) * 2.23694 / 2 ** .5
    t["sp_p"] = t.p_wad / 100; t["sp_sure"] = (t.f_nw_wad - 12.5) / t.sp_wad.clip(lower=.5); S = ["sp_wad", "sp_bod", "sp_p", "sp_sure"]; print("blank", t[S].isna().mean().max(), "| average spread by day out, mph", t.groupby("k").sp_wad.mean().round(1).tolist(), "| by season", t[t.k == 4].groupby(["part", "season"]).sp_wad.mean().round(1).tolist())
    r = np.random.RandomState(0); Z = [f"z_{c}" for c in S]
    for k, i in t.groupby(["part", "k"]).groups.items(): t.loc[i, Z] = t.loc[r.permutation(i), S].values
    def runs(add):
        D = lambda p: dict(kinds=(logi, tree, forest60), pool=True) if p == "summer" else dict(kinds=(logi, tree)); return pd.concat(Parallel(4)(delayed(job)(t[["part", "k", "season", "day", "good"] + C[p] + add], C[p] + add, p, k, z, **D(p)) for p in C for k in range(1, 8) for z in sorted(t[t.part == p].season.unique()))).reset_index(drop=True)
    b = runs([]); report(b, b, "ships")
    for n, a in (("spread", S), ("shuffled", Z)):
        x = runs(a); report(x, b, n)
        for p in C: q, o = x[x.part == p], b[b.part == p]; print("   ", p, "false greens", int(((o.p >= .5) & (o.good == 0)).sum()), "->", int(((q.p >= .5) & (q.good == 0)).sum()), "missed", int(((o.p < .5) & (o.good == 1)).sum()), "->", int(((q.p < .5) & (q.good == 1)).sum()))
