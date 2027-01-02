"""Train and score the week-ahead models the site runs (backend/waddell/week.py). Writes backend/waddell/week.joblib.

  python train_week.py table RAW TRUTH TABLE    raw forecasts (pull.py, pull_w.py, pull_ec.py, pull_ecw.py) + Bluff truth -> one table
  python train_week.py fit TABLE [--write]      score each season on models that never saw it, then fit on everything

The table is kept at /mnt/project-files/week-ahead/train_table.pkl, so a new idea needs no new download.
Good day: April to September, 16.7 mph for 2 hours (shared_build). October to March, winter_labels_backtest: that, plus
clearing wind from the northwest without big gusts. Compare a change with the printed log loss, day by day, each season
held out; it ships only if it beats the version it replaces.
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "backend"), os.path.join(HERE, ".."), os.path.join(HERE, "..", "summer_model")]
from waddell import week  # noqa: E402

LINE, LOOK = .5, .3                              # green line, and the winter "worth a second look" line


def _rows(a):
    raw, d = a
    run = date.fromisoformat(d)
    try:
        ge, gf = np.load(f"{raw}/out/ge_{d}.npy"), np.load(f"{raw}/out/gf_{d}.npy")
    except (OSError, ValueError):
        return []
    p = f"{raw}/out_ec/{d}.npy"
    ec = np.load(p) if os.path.exists(p) else None
    return [{"run": run, "day": run + timedelta(days=k), "k": k, **week.features(ge, gf, ec, run, k)} for k in range(1, 8)]


def table(raw, truth, out):
    import shared_build as SB
    good = {date.fromisoformat(str(k)[:10]): int(v) for k, v in SB.labels_from_truth(truth).items()}
    w = pd.read_csv(f"{truth}/winter_labels_backtest_2021_2026.csv")
    wgood = {date.fromisoformat(d): int(g) for d, g in zip(w.date, w.good)}
    mph = {}                                      # speed held for a total of 2 hours, 10:00 to 19:00
    for f in ("ikitesurf_bluff_winter_2021_2026.json", "ikitesurf_bluff_2021_2025.json", "ikitesurf_bluff_2026.json"):
        for d, v in json.load(open(f"{truth}/{f}")).items():
            m = v.get("mph")
            if m:
                n, sp = len(m), v.get("span_h", 24.)
                x = sorted([m[i] or 0 for i in range(n) if 10 <= i / n * sp < 19], reverse=True)
                mph[date.fromisoformat(d)] = x[int(np.ceil(120 / (sp * 60 / n))) - 1]
    runs = sorted(os.path.basename(p)[3:-4] for p in glob.glob(f"{raw}/out/ge_*.npy") if "tmp" not in p)
    with ProcessPoolExecutor(4) as ex:
        t = pd.DataFrame(sum(ex.map(_rows, [(raw, d) for d in runs], chunksize=40), []))
    t["part"] = [week.part(d) for d in t.day]
    t["good"] = [(good if p == "summer" else wgood).get(d, np.nan) for p, d in zip(t.part, t.day)]
    t["mph"] = [mph.get(d, np.nan) for d in t.day]
    t["season"] = [d.year - (p == "winter" and d.month < 7) for p, d in zip(t.part, t.day)]
    t = t[t.good.notna() & t.f_nw_wad.notna() & t.f_gnw_wad.notna()].reset_index(drop=True)
    t.to_pickle(out)
    print(t.groupby(["part", "season"]).agg(rows=("k", "size"), days=("day", "nunique"), speeds=("mph", "count"), good=("good", "mean"), ecmwf=("e_wad", "count")).round(2).to_string())


def fit(t, part, k, cols):
    """Models for one day out. April to September the chance learns from its neighbours' rows too (one day nearer and one further, with
    the day out as an input: three times the examples) and averages in a third kind of model, a forest. Held out, 2027-01-02: log loss
    better at six of seven days out and in 5 of 6 seasons, no more false greens, fewer missed good days. Winter gained nothing sure, so it
    stays on its own rows and two models. Tests: week_ideas.py."""
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    t, summer = t[t.part == part], part == "summer"
    q, v = t[t.k.between(k - summer, k + summer)], t[(t.k == k) & t.mph.notna()]
    near = cols + ["k"] * summer
    X, V, pre = q[near].values, v[cols].values, lambda m: make_pipeline(SimpleImputer(), StandardScaler(), m)
    return {"columns": cols, "good_columns": near,
            "good": [pre(LogisticRegression(C=.03, max_iter=500)).fit(X, q.good),
                     HC(max_depth=3, learning_rate=.04, max_iter=120, l2_regularization=5, min_samples_leaf=30, random_state=0).fit(X, q.good)]
            + [make_pipeline(SimpleImputer(), ExtraTreesClassifier(60, min_samples_leaf=5, max_features=.3, random_state=0)).fit(X, q.good)] * summer,
            "mph": [pre(RidgeCV(np.logspace(0, 4, 9))).fit(V, v.mph),
                    HR(max_depth=3, learning_rate=.04, max_iter=120, min_samples_leaf=30, random_state=0).fit(V, v.mph)]}


def say(m, q):
    X = q[m["columns"]].values
    return np.mean([c.predict_proba(q[m["good_columns"]].values)[:, 1] for c in m["good"]], 0), np.mean([c.predict(X) for c in m["mph"]], 0)


def main(path, write):
    from joblib import Parallel, delayed, dump
    from sklearn.metrics import log_loss
    t = pd.read_pickle(path)
    E = [c for c in t if c.startswith("e_")]
    W = [c for c in t if c[:2] in ("f_", "d_")] + ["s1", "c1"]
    # direction parts only help tell a south storm from clearing wind, so summer does without them, as tested
    C = {"summer": [c for c in W if c not in ("f_ns", "f_ew")], "winter": W}

    def held(part, k, s, full):
        q = t[(t.part == part) & (t.k == k)]
        tr, te = q[q.season != s], q[q.season == s]
        p, v = say(fit(t[t.season != s], part, k, C[part] + (E if full else [])), te)
        base = te.day.map(lambda d: d.month).map(tr.groupby(tr.day.map(lambda d: d.month)).good.mean())
        return pd.DataFrame(dict(part=part, k=k, season=s, full=full, run=te.run, day=te.day, good=te.good, mph=te.mph, p=p, v=v, base=base))
    jobs = [(p, k, s, f) for p in C for k in range(1, 8) for s in sorted(t[t.part == p].season.unique()) for f in (True, False)]
    R = pd.concat(Parallel(4)(delayed(held)(*j) for j in jobs)).reset_index(drop=True)
    ll = lambda y, p: log_loss(y, np.clip(p, .01, .99), labels=[0, 1])
    stats = {}
    for part, Q in R.groupby("part"):
        L = {n: [round(ll(q.good, q[c]), 3) for _, q in Q[Q.full == f].groupby("k")] for n, f, c in (("with ECMWF", True, "p"), ("NOAA only", False, "p"), ("usual for the month", True, "base"))}
        print(part, "log loss by day out"); [print(f"  {n:20}", v) for n, v in L.items()]
        q = Q[Q.full]
        g, each = q.groupby("k"), lambda f: [f(x) for _, x in q.groupby("k")]
        pct = lambda x: None if not len(x) else round(100 * float(x.mean()))
        stats[part] = {"days": int(g.size().min()), "first": int(q.season.min()), "last": int(max(d.year for d in q.day)),
                       "right": each(lambda x: pct((x.p >= LINE) == x.good)), "green_right": each(lambda x: pct(x.good[x.p >= LINE])),
                       "good_caught": each(lambda x: pct((x.p >= LINE)[x.good == 1])), "good_usual": pct(q.good),
                       "maybe_good": pct(q.good[(q.p >= LOOK) & (q.p < LINE)]), "good_at_maybe": each(lambda x: pct((x.p >= LOOK)[x.good == 1])),
                       "mph_err": each(lambda x: round(float((x.v - x.mph).abs().quantile(.8)), 1))}
        print(json.dumps(stats[part], indent=1).replace(",\n  ", ", "))
    R.to_pickle(path.replace(".pkl", "_held_out.pkl"))
    if write:
        M = Parallel(4)(delayed(fit)(t, p, k, C[p] + (E if f else [])) for p in C for k in range(1, 8) for f in (True, False))
        keys = [(p, k, "full" if f else "noaa") for p in C for k in range(1, 8) for f in (True, False)]
        dump({"version": "2027-01-02", "models": dict(zip(keys, M)), "ecmwf_inputs": E, "stats": stats,
              # offshore wind and pressure pull at which about half the days were good; winter pressure never gets there
              "needs": {"summer": {"offshore_nw_mph": 12.5, "pressure_mb": 1.7}, "winter": {"offshore_nw_mph": 17, "pressure_mb": None}}}, week.FILE, compress=3)
        print("wrote", week.FILE, os.path.getsize(week.FILE) // 1024, "KB")


if __name__ == "__main__":
    table(*sys.argv[2:5]) if sys.argv[1] == "table" else main(sys.argv[2], "--write" in sys.argv)
