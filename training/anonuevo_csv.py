"""Score the Ano Nuevo (069PG) morning wind from the user's 2023-26 CSV against the live 9am model.

Not a shipped input: the CSV is his download and is not on any branch. Usage: anonuevo_csv.py uni|score|null K SEEDS OFFSET
(run nulls with OMP_NUM_THREADS=1; two processes sharing two cores stall otherwise).
Results: claude/forecasting-guide-check-2026-12-25.md
"""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/wwt-fresh/training")
import scoreboard as S
from sklearn.metrics import log_loss
MISS, GREEN = 0.06, 0.94
DEG = dict(zip("N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split(), np.arange(16) * 22.5))

def load():
    t = pd.read_pickle("/tmp/ml2/f9_live.pkl"); t["date"] = t.date.astype(str)
    c = pd.read_csv("/mnt/user-data/uploads/Downloads/waddell_morning_inputs_v2_2023_2026.csv")
    d8, d5 = c.anonuevo_dir_8am.map(DEG), c.anonuevo_dir_5am.map(DEG)
    al = lambda d, ax=315: np.cos(np.radians(d - ax))
    f = pd.DataFrame({"date": c.date.astype(str),
        "an_spd8": c.anonuevo_wind_8am_mph, "an_gust8": c.anonuevo_gust_8am_mph,
        "an_al8": al(d8), "an_al5": al(d5), "an_nw8": c.anonuevo_wind_8am_mph * al(d8),
        "an_nwby9": c.anonuevo_nw_by_9am,
        "an_nw8_300": c.anonuevo_wind_8am_mph * al(d8, 300), "an_nw8_330": c.anonuevo_wind_8am_mph * al(d8, 330),
        "an_south": ((d8 >= 112.5) & (d8 <= 225) & (c.anonuevo_wind_8am_mph >= 3.5)).astype(float),
        "an_dir8": d8})
    m = pd.to_datetime(t.date)
    t = t[m.dt.month.between(4, 9) & m.dt.year.between(2023, 2026)].merge(f, on="date", how="left").reset_index(drop=True)
    an = [x for x in f.columns if x != "date"]
    base = [x for x in S.base_features(t, exclude=S.NOT_LIVE + S.BAND + an)]
    # drop inputs whose missingness is year-determined inside this window (the 46012 / 46042 confound)
    yd = [x for x in base if t.groupby("year")[x].apply(lambda s: s.notna().mean()).min() < 0.05]
    base = [x for x in base if x not in yd]
    return t, base, yd

def run(t, cols):
    good = t.good.values.astype(int)
    pr = S.loyo(t, cols); th = S.loyo_cutoffs(t, cols, MISS, GREEN)
    red, grn = th
    mm = pd.to_datetime(t.date).dt.month.between(5, 8).values
    def cnt(mask):
        p, g, r, gr = pr[mask], good[mask], red[mask], grn[mask]
        return dict(days=int(mask.sum()), wrong_red=int(((p < r) & (g == 1)).sum()), goods=int(g.sum()),
                    wrong_green=int(((p >= gr) & (g == 0)).sum()), greens=int((p >= gr).sum()),
                    reds=int((p < r).sum()), decided=float(((p < r) | (p >= gr)).mean()))
    o = cnt(np.ones(len(t), bool)); o["ll"] = float(log_loss(good, pr)); o["mjja"] = cnt(mm)
    ed = S.day_types(t).get("eddy days")
    if ed is not None: o["eddy"] = cnt(ed)
    o["years"] = {int(y): cnt((t.year == y).values) for y in sorted(t.year.unique())}
    return o, pr

def line(n, o):
    f = lambda d: f"red miss {d['wrong_red']/max(d['goods'],1):5.1%} ({d['wrong_red']:2d} wrong reds) | greens right {1-d['wrong_green']/max(d['greens'],1):5.1%} ({d['wrong_green']:2d} wrong of {d['greens']:3d}) | decided {d['decided']:5.1%}"
    print(f"{n:22s} ll {o['ll']:.4f} | {f(o)}\n{'':22s} May-Aug: {f(o['mjja'])}" + (f"\n{'':22s} eddy   : {f(o['eddy'])}" if 'eddy' in o else ""))

if __name__ == "__main__":
    t, base, yd = load()
    print(len(t), "days;", int(t.good.sum()), "good; base inputs", len(base), "; dropped year-determined:", len(yd), yd[:8])
    print("an blank days:", int(t.an_spd8.isna().sum()))
    mode = sys.argv[1]
    if mode == "uni":
        g = t.good
        print("nw_by_9am=1:", int((t.an_nwby9==1).sum()), "days, good", f"{g[t.an_nwby9==1].mean():.0%}", "| =0:", int((t.an_nwby9==0).sum()), f"{g[t.an_nwby9==0].mean():.0%}")
        s = t.an_south == 1
        print("steady southerly 8am:", int(s.sum()), "days, good", int(g[s].sum()), f"({g[s].mean():.0%})")
        print(t[s].groupby("year").good.agg(["size", "sum"]).T.to_string())
        mj = pd.to_datetime(t.date).dt.month.between(5, 8)
        print("  May-Aug:", int((s & mj).sum()), "days, good", int(g[s & mj].sum()))
        print("good southerly days:", t[s & (g == 1)].date.tolist())
        for c in ["an_nw8", "an_spd8", "an_gust8", "an_al8", "an_al5"]:
            q = pd.qcut(t[c], 4, duplicates="drop"); print(c, t.groupby(q).good.mean().round(2).tolist())
        from sklearn.metrics import roc_auc_score
        for c in ["an_nw8", "an_gust8", "an_nwby9", "KHAF_south", "h_anonuevo_off_nw", "grad"]:
            if c in t: 
                k = t[c].notna(); print("AUC", c, round(roc_auc_score(g[k], t.loc[k, c]), 3))
        print("corr an_nw8 with live inputs (top):"); cc = t[base].corrwith(t.an_nw8).abs().sort_values(ascending=False).head(6); print(cc.round(2).to_string())
    if mode == "score":
        res = {}
        res["baseline"], pb = run(t, base); line("baseline", res["baseline"])
        G = {"an_core3": ["an_spd8", "an_nw8", "an_nwby9"], "an_one": ["an_nw8"],
             "an_all6": ["an_spd8", "an_gust8", "an_al8", "an_al5", "an_nw8", "an_nwby9"],
             "p_300": ["an_spd8", "an_nw8_300", "an_nwby9"], "p_330": ["an_spd8", "an_nw8_330", "an_nwby9"],
             "p_gust": ["an_gust8", "an_nw8", "an_nwby9"]}
        P = {"baseline": pb}
        for n, c in G.items():
            res[n], P[n] = run(t, base + c); line(n, res[n])
        json.dump(res, open("/tmp/an/score.json", "w")); pd.DataFrame(P).assign(date=t.date, good=t.good, an_south=t.an_south).to_pickle("/tmp/an/pr.pkl")
    if mode == "null":
        k, seeds, off = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        out = []
        for s in range(off, off + seeds):
            d = t.copy(); rs = np.random.RandomState(1000 + s)
            nm = [f"_n{i}" for i in range(k)]
            for x in nm: d[x] = rs.normal(size=len(d))
            o, _ = run(d, base + nm); out.append(o); print(s, round(o["ll"], 4), o["wrong_red"], o["wrong_green"], o["greens"], round(o["decided"], 3), flush=True)
        json.dump(out, open(f"/tmp/an/null_{k}_{off}.json", "w"))
