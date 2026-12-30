"""Queue item 19: the eddy tracked through the day, as position and movement, with Monterey Bay kept separate.

The live model holds HRRR wind only as a NW component and a speed, so it cannot see ROTATION: a swirl and a weak
northwesterly can look alike. Here the 10 m wind at our points is fitted with a straight-line field (wind = mean + slope
north + slope east), which gives the spin (vorticity, counter-clockwise positive) of each water area.

    north   spin off Ano Nuevo and Half Moon Bay: at 9am, and how much it changes by 1-4pm in the 9am run
    bay     the same for Monterey Bay (Waddell offshore, buoy 46042, Salinas)
    reach   how far up the coast the 9am southerly gets in the model: the fitted latitude where the along-coast wind
            changes sign (clipped to the coast we cover), and how far that moves by 1-4pm

One group per table. Every group is two columns, judged against the same run on two random columns, on the overall
figures AND on the days the live model gets wrong (24 seeds).
    python training/eddy_track.py build
    OMP_NUM_THREADS=1 python training/eddy_track.py score --seeds 24
"""
import argparse, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend")]
import scoreboard as S  # noqa: E402
from subset_value import hard_day_ledger  # noqa: E402
AREA = {"north": ("b46012", "anonuevo_off", "waddell_off", "hmb"), "bay": ("waddell_off", "b46042", "salinas")}
LINE = ("b46042", "waddell_off", "anonuevo_off", "b46012", "hmb", "b46026")        # along the water, south to north
GROUPS = {"north": ["ed_north_9", "ed_north_move"], "bay": ["ed_bay_9", "ed_bay_move"], "reach": ["ed_reach_9", "ed_reach_move"]}


def spin(lat, lon, u, v):
    """Vorticity of the best straight-line field through the points, in knots per degree of latitude (NaN if any is missing)."""
    if np.isnan(u).any() or np.isnan(v).any(): return np.nan
    x, y = (np.array(lon) - np.mean(lon)) * np.cos(np.radians(np.mean(lat))), np.array(lat) - np.mean(lat)
    A = np.column_stack([np.ones(len(x)), x, y]); a, b = np.linalg.lstsq(A, u, rcond=None)[0], np.linalg.lstsq(A, v, rcond=None)[0]
    return b[1] - a[2]


def reach(lat, along):
    """Latitude up to which the wind comes from the south: walk north from the south end until it turns NW."""
    if np.isnan(along).any(): return np.nan
    if along[0] >= 0: return lat[0] - .1                       # already NW at the south end: no southerly tongue
    for i in range(1, len(lat)):
        if along[i] >= 0: return lat[i - 1] + (lat[i] - lat[i - 1]) * -along[i - 1] / (along[i] - along[i - 1])
    return lat[-1]


def features(dat="/tmp/dat"):
    from hrrr_history import POINTS as P
    x = pd.concat([pd.read_csv(f"{dat}/{y}_hrrr.csv") for y in range(2021, 2027)]); rows = {}
    for kind, col in (("anl9", "9"), ("run9", "pm")):
        q = x[(x["kind"] == kind) & ((x.valid_pt == "09:00") if kind == "anl9" else x.valid_pt.isin(["13:00", "14:00", "15:00", "16:00"]))]
        U, V = (q.pivot_table(index="date", columns="point", values=c, aggfunc="mean") for c in ("u_kt", "v_kt"))
        for d in U.index:
            r = rows.setdefault(str(d), {})
            for a, pts in AREA.items(): r[f"{a}_{col}"] = spin([P[p][0] for p in pts], [P[p][1] for p in pts], U.loc[d].reindex(list(pts)).values, V.loc[d].reindex(list(pts)).values)
            ln = sorted(LINE, key=lambda p: P[p][0]); u, v = U.loc[d].reindex(ln).values, V.loc[d].reindex(ln).values
            r[f"reach_{col}"] = reach([P[p][0] for p in ln], (u - v) / 2 ** .5)      # toward the southeast = NW wind
    f = pd.DataFrame(rows).T
    return pd.DataFrame({"date": f.index, **{c: (f[f"{g}_9"] if c.endswith("_9") else f[f"{g}_pm"] - f[f"{g}_9"]).values for g, cs in GROUPS.items() for c in cs}})


def load():
    t = pd.read_pickle("/tmp/ml/f9_live.pkl"); t = t[pd.to_datetime(t.date).dt.month.between(4, 9)].reset_index(drop=True); t["date"] = t.date.astype(str)
    C = S.base_features(t, exclude=S.NOT_LIVE + S.BAND); S.check_live_inputs(C, strict=True); return t, C


def run(t, cols):
    pr = S.loyo(t, cols); r, k = S.loyo_cutoffs(t, cols, .06, .94); return pr, r, k


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("do", choices=["build", "score"]); ap.add_argument("--seeds", type=int, default=24); a = ap.parse_args()
    t, C = load(); g = t.good.values.astype(int)
    if a.do == "build":
        f = t.merge(features(), on="date", how="left"); assert len(f) == len(t); f.to_pickle("/tmp/ml/f9_eddy_track.pkl")
        for grp, cs in GROUPS.items():
            for c in cs:
                r = f[C].corrwith(f[c]).abs().sort_values(ascending=False); q = pd.qcut(f[c], 4, duplicates="drop")
                print(f"{c:15s} blank {f[c].isna().groupby(f.year).sum().to_dict()}  closest live inputs {r.head(3).round(2).to_dict()}  good by quarter, low to high {f.groupby(q, observed=True).good.mean().round(2).tolist()}")
        sys.exit()
    from joblib import Parallel, delayed
    from sklearn.metrics import log_loss
    f = pd.read_pickle("/tmp/ml/f9_eddy_track.pkl"); jobs = {"live": (f, C), **{k: (f, C + v) for k, v in GROUPS.items()}}
    for s in range(a.seeds):
        z = f.copy(); rs = np.random.RandomState(s); z["_n0"], z["_n1"] = rs.normal(size=len(z)), rs.normal(size=len(z)); jobs[f"random {s}"] = (z, C + ["_n0", "_n1"])
    out = dict(zip(jobs, Parallel(n_jobs=4)(delayed(run)(*v) for v in jobs.values()))); T = S.day_types(f); T = {"overall": np.ones(len(f), bool), **T}
    b = out["live"]; bred, bgrn = b[0] < b[1], b[0] >= b[2]; rows = []
    for n, (p, r, k) in out.items():
        o, e = (S.score(p, g, (r, k), T[m]) for m in ("overall", "eddy days")); L = hard_day_ledger(g, bred, bgrn, p < r, p >= k)
        held = np.mean([((p[f.year == y] >= .5) == g[f.year == y]).mean() >= ((b[0][f.year == y] >= .5) == g[f.year == y]).mean() - 1e-9 for y in f.year.unique()])
        rows.append(dict(run=n, log_loss=log_loss(g, p), red_miss=100 * o["red_miss"], greens=100 * o["green_right"], decided=100 * o["decided"], right=100 * o["right"], held=held,
                         eddy_red_miss=100 * e["red_miss"], eddy_right=100 * e["right"], fixed_missed=L["fixed_missed"], fixed_wrong=L["fixed_wrong"], net=L["net"]))
    r = pd.DataFrame(rows).set_index("run"); r.to_csv("/tmp/ml/eddy_track.csv"); n = r[r.index.str.startswith("random")]
    print(r[~r.index.str.startswith("random")].round(3).to_string()); print(f"\n{len(n)} runs with two random columns"); print(n.agg(["min", "mean", "max"]).round(3).to_string())
    print("\ndistance from the random mean, in spreads"); print(((r.loc[list(GROUPS)] - n.mean()) / n.std()).round(2).to_string())
