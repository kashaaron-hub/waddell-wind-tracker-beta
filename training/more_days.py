"""Does training on MORE DAYS beat training on fewer, when the extra days lack one column?

Queue item 7, tested 2026-12-20. 109 summer days have a Bluff label and no feature row, and the
queue called this "blocked by the missing Oakland balloon export". The audit that day found the
blocker was only true of a *faithful* rebuild: every one of those days has HRRR, stations, buoys
and fog on the `data` branch, and `shared_build.balloon()` already degrades gracefully when the
balloon scratch files are absent. So the days can be recovered -- with `marine_layer_ft` missing
on them, which the booster takes on its own path.

**Why this needs its own harness.** The scoreboard compares two feature sets on the SAME days.
Here the feature set is identical and the DAYS change, so a plain scoreboard run would score the
two models on different populations and the comparison would be meaningless. Instead both models
are scored on exactly the original day set, and only the TRAINING pool differs:

    for each held-out year Y:
        baseline trains on  original rows, year != Y
        candidate trains on original + recovered rows, year != Y
        both are scored on original rows, year == Y

Cutoffs are nested inside the training years for each, as everywhere else.

    python training/more_days.py --base /tmp/ml/f9_lag2.pkl --plus /tmp/ml/f9_plus.pkl --live-features
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from scoreboard import BAND, NOT_LIVE, PARAMS, base_features, check_live_inputs, score


def in_season(df, months="4-9"):
    lo, hi = map(int, months.split("-"))
    return df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)


def heldout(train_pool, eval_df, cols, miss, green):
    """Predict each eval year from a model trained on the pool's other years; nested cutoffs."""
    pr = np.zeros(len(eval_df))
    red = np.zeros(len(eval_df))
    grn = np.zeros(len(eval_df))
    for y in sorted(eval_df.year.unique()):
        tr = train_pool[train_pool.year != y]
        te = (eval_df.year == y).values
        m = HistGradientBoostingClassifier(**PARAMS).fit(tr[cols], tr["good"])
        pr[te] = m.predict_proba(eval_df.loc[te, cols])[:, 1]
        # nested: cutoffs drawn from an inner leave-one-year-out inside the training pool only
        inner = np.zeros(len(tr))
        for y2 in sorted(tr.year.unique()):
            i_tr, i_te = (tr.year != y2).values, (tr.year == y2).values
            mi = HistGradientBoostingClassifier(**PARAMS).fit(tr.loc[i_tr, cols], tr.loc[i_tr, "good"])
            inner[i_te] = mi.predict_proba(tr.loc[i_te, cols])[:, 1]
        g = tr["good"].values
        red[te] = np.quantile(inner[g == 1], miss)
        grn[te] = next((t for t in np.arange(0.5, 0.995, 0.01)
                        if (g[inner >= t].mean() if (inner >= t).sum() else 0) >= green), 0.995)
    return pr, red, grn


def per_year(pr, good, red, grn, years):
    """The scoreboard's years_held rule: in how many held-out years is the candidate better?

    Added 2026-12-21, because the 12-20 result was deliberately not shipped without it: the
    project's rule needs a gain holding in >= 60% of years, and this harness reported overall
    figures only. Each year is scored with the cutoffs that year was predicted under.
    """
    rows = []
    for y in sorted(set(years)):
        m = (years == y)
        s = score(pr, good, (red, grn), m)
        s["year"] = int(y)
        s["log_loss"] = log_loss(good[m], np.clip(pr[m], 1e-6, 1 - 1e-6),
                                 labels=[0, 1])
        rows.append(s)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--plus", required=True)
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--live-features", action="store_true")
    a = ap.parse_args()

    base = in_season(pd.read_pickle(a.base), a.months)
    plus = in_season(pd.read_pickle(a.plus), a.months)
    excl = (NOT_LIVE + BAND) if a.live_features else []
    cols = base_features(base, exclude=excl)
    cols = [c for c in cols if c in plus.columns]
    extra = sorted(set(plus.date) - set(base.date))
    print(f"evaluation days {len(base)} (unchanged for both models)")
    print(f"training pool: baseline {len(base)}, candidate {len(plus)} (+{len(extra)} recovered)")
    print(f"features {len(cols)}; recovered days carry marine_layer_ft on "
          f"{plus[plus.date.isin(extra)]['marine_layer_ft'].notna().mean():.0%} of rows")

    if a.live_features:
        check_live_inputs(cols, strict=True)
    good = base.good.values.astype(int)
    years = base.year.values.astype(int)
    out, raw = [], {}
    for name, pool in (("baseline (fewer days)", base), ("candidate (more days)", plus)):
        pr, red, grn = heldout(pool, base, cols, a.miss, a.green)
        s = score(pr, good, (red, grn), np.ones(len(base), dtype=bool))
        s["model"] = name
        s["log_loss"] = log_loss(good, np.clip(pr, 1e-6, 1 - 1e-6))
        out.append(s)
        raw[name] = (pr, red, grn)
        print(f"  {name}: done", flush=True)
    df = pd.DataFrame(out)[["model", "red_miss", "green_right", "decided", "right", "log_loss"]]
    pd.set_option("display.width", 140)
    print()
    print(df.round(3).to_string(index=False))
    b, c = out[0], out[1]
    print(f"\ndeltas (candidate - baseline): red miss {c['red_miss']-b['red_miss']:+.2f} pts, "
          f"greens right {c['green_right']-b['green_right']:+.2f}, "
          f"decided {c['decided']-b['decided']:+.2f}, right {c['right']-b['right']:+.2f}, "
          f"log loss {c['log_loss']-b['log_loss']:+.4f}")

    # --- per-year, the rule's years_held criterion -------------------------------
    (pb, rb, gb) = raw["baseline (fewer days)"]
    (pc, rc, gc) = raw["candidate (more days)"]
    yb = per_year(pb, good, rb, gb, years)
    yc = per_year(pc, good, rc, gc, years)
    j = yb.merge(yc, on="year", suffixes=("_base", "_cand"))
    j["d_red_miss"] = j.red_miss_cand - j.red_miss_base
    j["d_green"] = j.green_right_cand - j.green_right_base
    j["d_decided"] = j.decided_cand - j.decided_base
    j["d_right"] = j.right_cand - j.right_base
    j["d_log_loss"] = j.log_loss_cand - j.log_loss_base
    print("\nper held-out year (candidate - baseline; negative red miss and log loss are better)")
    print(j[["year", "days_base", "d_red_miss", "d_green", "d_decided", "d_right",
             "d_log_loss"]].round(4).to_string(index=False))
    n = len(j)
    held = {
        "red miss not worse": int((j.d_red_miss <= 1e-9).sum()),
        "log loss better": int((j.d_log_loss < 0).sum()),
        "decided better": int((j.d_decided > 0).sum()),
        "right not worse": int((j.d_right >= -1e-9).sum()),
    }
    print("\nyears_held (rule needs >= 60%, i.e. 4 of 6):")
    for k, v in held.items():
        print(f"  {k:22s} {v}/{n}  {'PASS' if v / n >= 0.6 else 'FAIL'}")


if __name__ == "__main__":
    main()
