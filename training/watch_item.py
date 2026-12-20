"""On an uncertain day, what should the rider WATCH, and at what number does it decide?

User, 2026-12-20: "you already say that it's a coin flip so probably don't need to add more than
that, but just give them a clear direction of what to look out for to be able to make a final
decision."

So the flag's job is not to restate the odds. It is to name **one observable, one clock time and
one threshold**, measured on the days that are actually uncertain.

Method, and the three things that make it honest:

  1. **Uncertain days are defined out-of-fold.** The 9am model's leave-one-year-out chance, with
     nested cutoffs; the uncertain set is the days it calls neither red nor green.
  2. **The threshold is fitted leave-one-year-out too.** Chosen on five seasons, applied to the
     sixth. A threshold picked on the day it grades is the pooled-cutoff mistake again.
  3. **The null includes the search.** We try a handful of observables at a handful of times and
     then report the best one, so the floor must be the *maximum* AUC reachable over that same
     search space under labels shuffled within year. Comparing the winner to a single-variable
     null would be the 2026-12-17 subset mistake with an extra multiplicity on top.

    python training/watch_item.py --table /tmp/ml/f9_lag2.pkl --truth /tmp/ml/F.pkl
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scoreboard import BAND, NOT_LIVE, base_features, loyo, loyo_cutoffs

# Declared BEFORE looking at any result, and kept short on purpose: every extra candidate widens
# the max-statistic null. All are things a rider can already see on the page, and each has a
# stated reason to lead the beach.
WATCH = [
    ("KHAF_nw", "Half Moon Bay NW component", "measured ~1h lead on the Bluff, 17,133 half-hour pairs"),
    ("KHAF_spd", "Half Moon Bay wind speed", "same lead, without the direction projection"),
    ("46012_nw", "Buoy 46012 NW component", "the upwind offshore flow the 9am rule already uses"),
    ("46042_nw", "Buoy 46042 NW component", "the inshore eddy/flow indicator"),
    ("46026_nw", "Buoy 46026 NW component", "the northern approach"),
    ("KSFO_nw", "SFO NW component", "the bay-side sea breeze"),
    ("truth", "the Bluff sensor", "the day may simply have started"),
]
HOURS = (10.0, 11.0, 12.0)      # F.pkl stores the half-hour as a float


def heldout_rule(x, good, year, lo_is_bad=True):
    """Leave-one-year-out threshold rule: pick the cut on five seasons, score it on the sixth.

    Returns (held-out accuracy, mean chosen threshold, held-out good-rate above and below).
    """
    pred = np.full(len(x), np.nan)
    cuts = []
    for y in np.unique(year):
        tr, te = (year != y), (year == y)
        xt, gt = x[tr], good[tr]
        ok = ~np.isnan(xt)
        if ok.sum() < 20 or len(np.unique(gt[ok])) < 2:
            continue
        grid = np.quantile(xt[ok], np.arange(0.10, 0.91, 0.02))
        acc = [( (xt[ok] >= c) == (gt[ok] == 1) ).mean() for c in grid]
        c = grid[int(np.argmax(acc))]
        cuts.append(c)
        pred[te] = (x[te] >= c).astype(float)
    m = ~np.isnan(pred) & ~np.isnan(x)
    if m.sum() == 0:
        return np.nan, np.nan, np.nan, np.nan
    above, below = m & (pred == 1), m & (pred == 0)
    return (((pred[m] == 1) == (good[m] == 1)).mean(), float(np.mean(cuts)),
            good[above].mean() if above.sum() else np.nan,
            good[below].mean() if below.sum() else np.nan)


GREEN_TARGET = 0.85      # a "green" number must deliver at least this often, held out
RED_TARGET = 0.35        # a "red" number must deliver at most this often, held out
MIN_N = 15               # a cut nobody's reading ever reaches is not a target


def two_sided_targets(x, good, year):
    """A green number and a red number, each fitted on five seasons and scored on the sixth.

    The single best-accuracy cut the search returns is not what a rider asked for: he wants a
    number that settles it one way and a number that settles it the other. So fit both ends
    separately -- and report honestly when one of them does not exist. On this data the green end
    is strong and the red end is weak, which is a fact about Waddell, not a tuning failure: even
    at the very bottom of the noon range nearly a third of these days still come on.
    """
    grid = np.arange(2.0, 22.1, 1.0)
    g_cut, r_cut = {}, {}
    for y in np.unique(year):
        tr = (year != y)
        xt, gt = x[tr], good[tr]
        ok = ~np.isnan(xt)
        hits = [v for v in grid
                if (xt[ok] >= v).sum() >= MIN_N and gt[ok][xt[ok] >= v].mean() >= GREEN_TARGET]
        g_cut[y] = min(hits) if hits else np.nan
        lows = [v for v in grid
                if (xt[ok] < v).sum() >= MIN_N and gt[ok][xt[ok] < v].mean() <= RED_TARGET]
        r_cut[y] = max(lows) if lows else np.nan

    def score(cuts, above):
        hit = np.zeros(len(x), dtype=bool)
        for y in np.unique(year):
            c = cuts[y]
            if np.isnan(c):
                continue
            m = (year == y) & ~np.isnan(x)
            hit |= m & ((x >= c) if above else (x < c))
        if hit.sum() == 0:
            return None
        used = [c for c in cuts.values() if not np.isnan(c)]
        pct = float(good[hit].mean()) * 100
        holds = (pct >= GREEN_TARGET * 100) if above else (pct <= RED_TARGET * 100)
        out = {"cut_mph": round(float(np.mean(used)), 1), "n": int(hit.sum()),
               "good_pct": round(pct, 1), "holds": bool(holds),
               "coverage_pct": round(float(hit.sum()) / int((~np.isnan(x)).sum()) * 100, 1),
               "years_with_a_cut": len(used)}
        if not above:
            out["other_side_good_pct"] = None
        return out

    g, r = score(g_cut, True), score(r_cut, False)
    # What happens BELOW the green number, measured the same held-out way. This is the honest
    # "don't go home" figure, and it replaces the red target when the red target does not hold.
    if g:
        below = np.zeros(len(x), dtype=bool)
        for y in np.unique(year):
            c = g_cut[y]
            if not np.isnan(c):
                below |= (year == y) & ~np.isnan(x) & (x < c)
        if below.sum():
            g["below_n"] = int(below.sum())
            g["below_good_pct"] = round(float(good[below].mean()) * 100, 1)
    return g, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--truth", required=True, help="F.pkl, half-hourly station + Bluff readings")
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--perms", type=int, default=400)
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="", help="write the shipped artifact, e.g. backend/waddell/watch_item.json")
    a = ap.parse_args()

    df = pd.read_pickle(a.table)
    lo, hi = map(int, a.months.split("-"))
    df = df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)
    cols = base_features(df, exclude=NOT_LIVE + BAND)
    good_all = df.good.values.astype(int)

    pr = loyo(df, cols)
    red, grn = loyo_cutoffs(df, cols, a.miss, a.green)
    unc = (pr >= red) & (pr < grn)
    print(f"{len(df)} days, {good_all.sum()} good. Out-of-fold, the 9am model leaves "
          f"{unc.sum()} days undecided ({unc.mean():.1%}).")
    print(f"Of those undecided days {good_all[unc].mean():.1%} turned out good "
          f"-- against {good_all.mean():.1%} overall. That is the coin flip.\n")

    F = pd.read_pickle(a.truth)
    sub = df.loc[unc, ["date", "year"]].reset_index(drop=True)
    good = good_all[unc]
    year = sub.year.values

    # assemble every (observable, hour) column for the uncertain days
    grid, labels = {}, {}
    for hh in HOURS:
        snap = F[F.h == hh].drop_duplicates("date").set_index("date")
        for col, name, why in WATCH:
            if col not in snap.columns:
                continue
            key = "%s@%02d:00" % (col, int(hh))
            grid[key] = snap[col].reindex(sub.date).values.astype(float)
            labels[key] = (name, why, hh)

    rows = []
    for key, x in grid.items():
        ok = ~np.isnan(x)
        if ok.sum() < 60 or len(np.unique(good[ok])) < 2:
            continue
        auc = roc_auc_score(good[ok], x[ok])
        acc, cut, p_above, p_below = heldout_rule(x, good, year)
        rows.append({"watch": key, "n": int(ok.sum()), "auc": auc, "heldout_acc": acc,
                     "cut": cut, "good_above": p_above, "good_below": p_below})
    R = pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)
    print(R.round(3).to_string(index=False))

    # ---- the max-statistic null: labels shuffled within year, best of the SAME search space ----
    rng = np.random.default_rng(7)
    keys = list(R.watch)
    maxes = []
    for _ in range(a.perms):
        g = good.copy()
        for y in np.unique(year):
            m = year == y
            g[m] = rng.permutation(g[m])
        best = 0.0
        for key in keys:
            x = grid[key]
            ok = ~np.isnan(x)
            if len(np.unique(g[ok])) < 2:
                continue
            best = max(best, roc_auc_score(g[ok], x[ok]))
        maxes.append(best)
    mx = np.array(maxes)
    win = R.iloc[0]
    print(f"\nsearch space {len(keys)} (observable x hour), {a.perms} label shuffles within year")
    print(f"null best-of-search AUC: mean {mx.mean():.3f}, 95th {np.quantile(mx,0.95):.3f}, "
          f"max {mx.max():.3f}")
    p = float((mx >= win.auc).mean())
    print(f"winner {win.watch}: AUC {win.auc:.3f}, p = {p:.4f} "
          f"({'CLEARS' if p < 0.05 else 'INSIDE'} the search-corrected floor)")
    if a.out:
        R.to_csv(a.out, index=False)
        print("wrote", a.out)

    wx = grid[win.watch]
    tgt_green, tgt_red = two_sided_targets(wx, good, year)
    print("\ntwo-sided targets on " + win.watch + ", fitted leave-one-year-out:")
    print("  green:", tgt_green)
    print("  red:  ", tgt_red)

    if a.json:
        import json
        name, why, hh = labels[win.watch]
        art = {
            "measured_on": str(pd.Timestamp.now("UTC").date()),
            "note": ("Generated by training/watch_item.py -- do not hand-edit. Every figure the "
                     "page shows for an undecided day comes from here."),
            "seasons": sorted(int(y) for y in pd.unique(df.year)),
            "days": int(len(df)),
            "undecided_days": int(unc.sum()),
            "undecided_pct": round(float(unc.mean()) * 100, 1),
            "undecided_good_pct": round(float(good_all[unc].mean()) * 100, 1),
            "all_days_good_pct": round(float(good_all.mean()) * 100, 1),
            "targets": {"green": tgt_green, "red": tgt_red,
                        "green_target_pct": int(GREEN_TARGET * 100),
                        "red_target_pct": int(RED_TARGET * 100),
                        "rideable_mph": 16.7},
            "watch": {"column": win.watch.split("@")[0], "name": name, "at": hh,
                      "why": why, "cut_mph": round(float(win.cut), 1),
                      "n": int(win.n), "auc": round(float(win.auc), 3),
                      "good_above_pct": round(float(win.good_above) * 100, 1),
                      "good_below_pct": round(float(win.good_below) * 100, 1)},
            "search": {"space": int(len(keys)), "perms": int(a.perms),
                       "null_mean_auc": round(float(mx.mean()), 3),
                       "null_p95_auc": round(float(np.quantile(mx, 0.95)), 3),
                       "null_max_auc": round(float(mx.max()), 3),
                       "p": round(p, 4)},
        }
        with open(a.json, "w") as f:
            json.dump(art, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote", a.json)


if __name__ == "__main__":
    main()
