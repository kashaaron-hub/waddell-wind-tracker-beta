"""Do the two spin groups of eddy_track.py survive (1) being rebuilt from slightly different points and (2) the steadier model?

(1) A real circulation signal should shrink a little when one point is swapped, not vanish. (2) The percentage riders see
averages several models, so a gain that exists only in the l2 = 1 model never reaches the page.
    OMP_NUM_THREADS=1 python training/eddy_track_perturb.py
"""
from eddy_track import *  # noqa: F401,F403
import eddy_track as E
from joblib import Parallel, delayed
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from hybrid import gb, member

VAR = {"north": {"as built": None, "no 46012 point": ("anonuevo_off", "waddell_off", "hmb"), "no Ano Nuevo": ("b46012", "waddell_off", "hmb"), "no Waddell offshore": ("b46012", "anonuevo_off", "hmb"),
                 "no Half Moon Bay": ("b46012", "anonuevo_off", "waddell_off"), "46026 for 46012": ("b46026", "anonuevo_off", "waddell_off", "hmb")},
       "bay": {"as built": None, "Ano Nuevo for Waddell": ("anonuevo_off", "b46042", "salinas"), "beach for offshore": ("waddell", "b46042", "salinas"), "plus Ano Nuevo": ("waddell_off", "anonuevo_off", "b46042", "salinas")}}


def shown(m, g, yr):
    s = np.zeros(len(g))
    for y in np.unique(yr): a = yr != y; s[~a] = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.99).fit(m[1][y][a], g[a]).predict(m[0][~a])
    return log_loss(g, s)


if __name__ == "__main__":
    t, C = load(); g, yr = t.good.values.astype(int), t.year.values; jobs, tab = {}, {}
    for grp, vs in VAR.items():
        for n, pts in vs.items():
            keep = dict(E.AREA)
            if pts: E.AREA[grp] = pts
            f = t.merge(features(), on="date", how="left"); E.AREA.clear(); E.AREA.update(keep); jobs[f"{grp}: {n}"] = f[C + GROUPS[grp]]; tab[f"{grp}: {n}"] = f
    base = tab["north: as built"]; jobs["both groups"] = base[C + GROUPS["north"] + GROUPS["bay"]]; jobs["live"] = base[C]
    l2 = {"live": base[C], "north": jobs["north: as built"], "bay": jobs["bay: as built"], "both groups": jobs["both groups"]}
    for s in range(8): r = np.random.RandomState(100 + s); l2[f"random {s}"] = base[C].assign(_a=r.normal(size=len(g)), _b=r.normal(size=len(g)))
    K = [(k, v, 1.) for k, v in jobs.items()] + [(k, v, 20.) for k, v in l2.items()]
    out = Parallel(n_jobs=4)(delayed(member)(v.values.astype(float), g, yr, gb(l2_regularization=l)) for _, v, l in K); rows = []
    for (k, _, l), m in zip(K, out):
        r, c = np.zeros(len(g)), np.zeros(len(g))
        for y in np.unique(yr): a = yr != y; r[~a], c[~a] = S.thresholds(m[1][y][a], g[a], .06, .94)
        o = S.score(m[0], g, (r, c), np.ones(len(g), bool)); rows.append((f"l2={l:.0f}", k, log_loss(g, m[0]), shown(m, g, yr), 100 * o["red_miss"], 100 * o["green_right"], 100 * o["decided"], 100 * o["right"]))
    print(pd.DataFrame(rows, columns="model group raw_loss calibrated_loss red_miss greens decided right".split()).round(4).to_string(index=False))
