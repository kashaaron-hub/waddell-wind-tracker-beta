"""W4: does ECMWF's AI model (AIFS) know something the Week forecast does not? It is on file only from March 2024, so it is scored as a small
correction on top of the held-out chances that ship: logistic on the chance plus AIFS columns, each season held out. Controls: the chance alone
through the same step, and AIFS shuffled within the day out.
    OMP_NUM_THREADS=1 python aifs_test.py TABLE HELD_OUT AIFS.csv"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def ll(p, g): p = np.clip(p, .01, .99); return -np.log(np.where(g == 1, p, 1 - p))


if __name__ == "__main__":
    t = pd.read_pickle(sys.argv[1]); t["run"] = pd.to_datetime(t.run); t["day"] = pd.to_datetime(t.day)
    h = pd.read_pickle(sys.argv[2]); h = h[h.full].drop(columns="run"); h["day"] = pd.to_datetime(h.day); a = pd.read_csv(sys.argv[3], parse_dates=["run"]); print(len(a), "rows, blank", a["10u_wad"].isna().sum())
    nw = lambda u, v: -(u * np.sin(np.radians(315)) + v * np.cos(np.radians(315))) * 2.23694
    for p in ("wad", "bod", "sur"): a[f"a_{p}"] = nw(a[f"10u_{p}"], a[f"10v_{p}"])
    a["a_925"] = nw(a.u925_wad, a.v925_wad); a["a_grad"] = (a.msl_sfo - a.msl_sac) / 100; a["a_ns"] = (a.msl_acv - a.msl_mry) / 100; a["a_t850"] = a.t850_wad - 273.15; A = [c for c in a if c.startswith("a_")]
    x = h.merge(t[["run", "day", "k", "e_wad", "f_gnw_wad"]], on=["day", "k"]).merge(a[["run", "k"] + A], on=["run", "k"]).dropna(subset=A).reset_index(drop=True); x["lo"] = np.log(x.p.clip(.01, .99) / (1 - x.p.clip(.01, .99))); x["lok"] = x.lo * (x.k - 4)
    r = np.random.RandomState(0); Z = ["z" + c for c in A]
    for _, i in x.groupby(["part", "k"]).groups.items(): x.loc[i, Z] = x.loc[r.permutation(i), A].values
    for part, q in x.groupby("part"):
        q = q.reset_index(drop=True); print("\n", part, len(q), "rows", q.groupby("season").day.nunique().to_dict())
        print("  AUC by day out: " + " | ".join(f"{c} " + " ".join(f"{roc_auc_score(g.good, g[c].fillna(g[c].mean())):.2f}" for _, g in q.groupby("k")) for c in ("a_wad", "e_wad", "f_gnw_wad", "p")))
        D = {"ships, as is": q.p.values}
        for n, c in {"chance alone": [], "+ AIFS wind": ["a_wad"], "+ AIFS all": A, "+ shuffled": Z}.items():
            o = np.full(len(q), np.nan); c = ["lo", "lok"] + c
            for s in q.season.unique(): m = (q.season == s).values; o[m] = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000)).fit(q.loc[~m, c], q.good[~m]).predict_proba(q.loc[m, c])[:, 1]
            D[n] = o
        g = q.good.values; W = q.day.dt.strftime("%G%V").values; U = np.unique(W); ix = [np.where(W == u)[0] for u in U]
        for n, o in D.items():
            d = ll(o, g) - ll(D["chance alone"], g); bs = [d[np.concatenate([ix[j] for j in np.random.RandomState(i).randint(0, len(U), len(U))])].mean() for i in range(500)]
            print(f"  {n:13s} {ll(o, g).mean():.4f} change {d.mean():+.4f} ({np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}) by k " + " ".join(f"{ll(o, g)[q.k == k].mean():.3f}" for k in range(1, 8)) + " seasons " + " ".join(f"{d[q.season == s].mean():+.3f}" for s in sorted(q.season.unique())) + f" | false greens {int(((o >= .5) & (g == 0)).sum())} missed {int(((o < .5) & (g == 1)).sum())}")
