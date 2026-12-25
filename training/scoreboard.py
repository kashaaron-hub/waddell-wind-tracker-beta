"""Model scoreboard: a change ships only if it beats the version it replaces.

Every candidate is scored against the current model on the same days, with the same
leave-one-year-out test (each year predicted by a model trained on the other years).

Reported, in priority order:
  1. red misses (share of good days called red; target <= 5%)
  2. green right (target >= 90%)
  3. decided (share of days called red or green; higher = fewer yellows). A TIEBREAK-ish gate
     since 2026-12-22: it only fails a candidate past DECIDED_MARGIN, because its own noise floor
     is wider than the margins it used to reject on.
  4. right at 50% and log loss (tiebreak)
Broken down overall, by day type, and by year. A small overall gain only counts if it
holds in most years and no day type gets worse.

Usage:
  python training/scoreboard.py --table f9b.pkl --add band_ratio,band_diff
  (the table needs date, year, good and feature columns; --drop removes features)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

SKIP = {"date", "year", "good", "month", "prev_good"}
# Kept in step with training/summer_model/train_shadow.py: the shipped model trains without
# these, so --live-features makes "old" the feature set that is actually deployed.
NOT_LIVE = ["inv_9am", "KWVI_spd", "KWVI_nw", "KWVI_south", "KSQL_nw", "wt_sf", "wt_sc"]
BAND = ["band_ratio", "band_diff"]
# l2 = 1. It was 20 for a few hours on 2026-12-21 and went back the same day, by the user's decision:
# l2 = 20 improves the RAW chance (log loss 0.319 -> 0.286) but not the corrected chance the page
# shows (0.293 -> 0.296), and it missed 29 good days of 484 instead of 27.
# PARAMS must describe WHAT SHIPS; test_shipped_params.py compares it with the bundle.
PARAMS = dict(max_depth=4, learning_rate=0.05, max_iter=300,
              l2_regularization=1.0, min_samples_leaf=25)
# How far "decided" may fall before a candidate FAILS on it. Widened from 0 by the user,
# 2026-12-22, and the reason is measurement rather than taste: one column of pure random numbers
# moves this figure by up to +/-1.7 points (null_check.py, 12-16 and re-measured 12-22), so a gate
# at zero rejects on a dice roll. Froude failed it by -1.7 and the fog-field PCA by -1.0, both
# inside that spread. At 2 points the gate still catches a candidate that genuinely wrecks
# decisiveness and no longer rejects noise.
# KEPT UNDER REVIEW at the user's request: verdict() reports on_decided_margin=True whenever a
# candidate passes ONLY because of this widening, so anything shipped on the strength of it is
# visible rather than silent. Froude is NOT revived by this -- it died on the perturbation test.
DECIDED_MARGIN = 0.02

# Red miss is NOT widened, and must not be: it is the accuracy guarantee and one of the user's two
# equal top priorities (2026-12-23, his call after the winter extras failed on one day out of 54).
# But a rejection that falls inside the figure's own noise floor should not be invisible, so
# verdict() reports on_red_margin=True when a candidate fails ONLY on red miss and the shortfall is
# inside RED_MISS_NOISE. The flag changes no verdict -- it marks a rejection the sample cannot
# resolve, so it can be re-measured when there is more truth rather than quietly retried.
# Default is the SUMMER floor: a one-column null on f9_live.pkl spans red miss 5.4-6.8%
# (12 seeds, 2026-12-22), i.e. +/-0.7 points about the null mean. The winter arm is far noisier
# (+/-3.7 points on 54 good days in five winters); pass red_noise= explicitly when scoring winter.
RED_MISS_NOISE = 0.007


def base_features(df, exclude=()):
    return [c for c in df.columns
            if c not in SKIP and c not in exclude and df[c].dtype != object
            and df[c].notna().mean() > 0.2 and df[c].nunique() > 1]


def live_mismatch(cols, bundle=None):
    """(missing, extra) inputs relative to the deployed 9am model; ([], []) when they match.

    2026-12-21: the l2 change was put to the user on a table whose marine_layer_ft was blank on
    every row and which carried dwp_n instead. Both sets had 90 columns, so the count looked right.
    """
    import os
    import joblib
    here = os.path.dirname(os.path.abspath(__file__))
    bundle = bundle or os.path.join(here, "..", "backend", "waddell", "summer_ml.joblib")
    live = joblib.load(bundle)["variants"]["base"]["columns"]
    return sorted(set(live) - set(cols)), sorted(set(cols) - set(live))


def check_live_inputs(cols, strict=False):
    missing, extra = live_mismatch(cols)
    if missing or extra:
        msg = (f"BASELINE IS NOT THE LIVE MODEL: missing {missing}, extra {extra}. "
               "Build the table with training/summer_model/live_table.py")
        if strict:
            raise SystemExit(msg)
        print("WARNING: " + msg)


def loyo(df, cols, params=None):
    """Each year predicted by a model trained on the others. `params` defaults to the live PARAMS."""
    pr = np.zeros(len(df))
    for y in df.year.unique():
        tr, te = (df.year != y).values, (df.year == y).values
        m = HistGradientBoostingClassifier(**(params or PARAMS)).fit(df.loc[tr, cols], df.loc[tr, "good"])
        pr[te] = m.predict_proba(df.loc[te, cols])[:, 1]
    return pr


def thresholds(pr, good, miss=0.05, green=0.90):
    red = np.quantile(pr[good == 1], miss)
    grn = next((t for t in np.arange(0.5, 0.995, 0.01) if good[pr >= t].mean() >= green), 0.995)
    return red, grn


def loyo_cutoffs(df, cols, miss=0.05, green=0.90):
    """Per-day red/green cutoffs set WITHOUT seeing the day being graded.

    For each held-out year Y the cutoffs come from a nested leave-one-year-out run inside
    the five training years, so the lines are drawn on days the grader has not scored yet.
    Pooling all six years (what thresholds() does) lets the test year set its own pass mark
    and flatters every absolute number. train_shadow.py still pools on purpose: at deploy
    time there is no held-out year and all history should inform the shipped cutoffs.
    """
    red = np.zeros(len(df)); grn = np.zeros(len(df))
    years = list(df.year.unique())
    for y in years:
        tr = (df.year != y).values
        inner = np.zeros(int(tr.sum()))
        sub = df.loc[tr].reset_index(drop=True)
        for y2 in sub.year.unique():
            itr, ite = (sub.year != y2).values, (sub.year == y2).values
            m = HistGradientBoostingClassifier(**PARAMS).fit(sub.loc[itr, cols], sub.loc[itr, "good"])
            inner[ite] = m.predict_proba(sub.loc[ite, cols])[:, 1]
        r, g = thresholds(inner, sub.good.values.astype(int), miss=miss, green=green)
        te = (df.year == y).values
        red[te], grn[te] = r, g
    return red, grn


def score(pr, good, th, mask):
    p, g = pr[mask], good[mask]
    red, grn = th
    red = red[mask] if isinstance(red, np.ndarray) else red
    grn = grn[mask] if isinstance(grn, np.ndarray) else grn
    return {
        "days": int(mask.sum()),
        "red_miss": ((p < red) & (g == 1)).sum() / max(g.sum(), 1),
        "green_right": g[p >= grn].mean() if (p >= grn).any() else np.nan,
        "decided": ((p < red) | (p >= grn)).mean(),
        "right": ((p >= 0.5) == g).mean(),
    }


def day_types(df):
    doy = pd.to_datetime(df.date).dt.dayofyear
    t = {"spring clearing": (doy < 167).values, "summer thermal": (doy >= 167).values}
    if "KHAF_south" in df and "46042_nw" in df:
        t["eddy days"] = ((df.KHAF_south > 0.5) | (df["46042_nw"] < 0)).values
    return t


def compare(df, old_cols, new_cols, honest=True, miss=0.05, green=0.90):
    good = df.good.values.astype(int)
    a, b = loyo(df, old_cols), loyo(df, new_cols)
    if honest:
        ta, tb = loyo_cutoffs(df, old_cols, miss, green), loyo_cutoffs(df, new_cols, miss, green)
    else:
        ta, tb = thresholds(a, good, miss, green), thresholds(b, good, miss, green)
    rows = []
    groups = {"overall": np.ones(len(df), bool), **day_types(df)}
    groups.update({f"year {y}": (df.year == y).values for y in sorted(df.year.unique())})
    for name, m in groups.items():
        for label, pr, th in (("old", a, ta), ("new", b, tb)):
            rows.append({"group": name, "model": label, **score(pr, good, th, m)})
    out = pd.DataFrame(rows)
    ll = (log_loss(good, a), log_loss(good, b))
    return out, ll


def verdict(out, miss=0.05, green=0.90, red_noise=None):
    o = out[out.group == "overall"].set_index("model")
    red_bar = max(miss, o.loc["old", "red_miss"])
    ok_miss = o.loc["new", "red_miss"] <= red_bar + 1e-9
    ok_green = o.loc["new", "green_right"] >= min(green, o.loc["old", "green_right"]) - 1e-9
    better = o.loc["new", "decided"] - o.loc["old", "decided"]
    on_margin = -DECIDED_MARGIN <= better < 0
    red_over = float(o.loc["new", "red_miss"] - red_bar)
    years = out[out.group.str.startswith("year")].pivot(index="group", columns="model", values="right")
    held = (years["new"] >= years["old"] - 1e-9).mean()
    types = out[~out.group.str.startswith(("year", "overall"))].pivot(index="group", columns="model", values="right")
    worse = list(types.index[types["new"] < types["old"] - 0.01])
    passed = ok_miss and ok_green and better >= -DECIDED_MARGIN and held >= 0.6 and not worse
    # Fails on red miss alone, by less than the figure's measured noise: the rejection stands
    # (red miss is not widened), but it is a rejection the sample cannot resolve.
    others_ok = ok_green and better >= -DECIDED_MARGIN and held >= 0.6 and not worse
    on_red = (not ok_miss) and others_ok and 0 < red_over <= (RED_MISS_NOISE if red_noise is None else red_noise) + 1e-9
    # The red-miss bar is the LOOSER of the target and the baseline, which is right when the
    # baseline is already over target and wrong when it is not: a candidate whose red miss rose a
    # full point can still print PASS because it squeaked under `miss`. 2026-12-25: SFO-WMC did
    # exactly that (5.0 -> 6.0% and PASS). The verdict is unchanged -- the bar is the user's -- but
    # a rise in the figure that is one of his two equal top priorities must not be silent.
    rose = float(o.loc["new", "red_miss"] - o.loc["old", "red_miss"])
    return passed, dict(red_ok=ok_miss, green_ok=ok_green, decided_change=better,
                        on_decided_margin=bool(on_margin),
                        red_miss_over_bar=red_over, on_red_margin=bool(on_red),
                        red_miss_rose=rose if rose > 1e-9 else 0.0,
                        years_held=held, day_types_worse=worse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--add", default="")
    ap.add_argument("--drop", default="")
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.05,
                    help="target share of good days called red (live model ships at 0.06)")
    ap.add_argument("--green", type=float, default=0.90,
                    help="target share of greens that are good (live model ships at 0.94)")
    ap.add_argument("--exclude", default="",
                    help="features to keep out of BOTH models, e.g. train_shadow's NOT_LIVE set")
    ap.add_argument("--live-features", action="store_true",
                    help="exclude exactly what train_shadow.py excludes, so 'old' is the shipped feature set")
    ap.add_argument("--save", default="",
                    help="append every per-group row to this CSV ledger (claude/input-ledger.csv). "
                         "The point is CONDITIONAL comparison: a candidate can lose overall and win "
                         "on eddy days, and a printed table nobody keeps cannot show that.")
    ap.add_argument("--name", default="", help="candidate name for the ledger row")
    a = ap.parse_args()
    df = pd.read_pickle(a.table) if a.table.endswith(".pkl") else pd.read_csv(a.table)
    lo, hi = map(int, a.months.split("-"))
    df = df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)
    add = [c for c in a.add.split(",") if c]
    drop = [c for c in a.drop.split(",") if c]
    excl = [c for c in a.exclude.split(",") if c]
    if a.live_features:
        excl += NOT_LIVE + BAND
    old = base_features(df, exclude=add + excl)
    new = [c for c in old if c not in drop] + add
    out, ll = compare(df, old, new, miss=a.miss, green=a.green)
    pd.set_option("display.width", 140)
    # 2026-12-15: a candidate table that still holds OTHER candidate columns silently puts them
    # in the baseline, so "old" is not the current model and the comparison is meaningless.
    # Print both feature counts so that shows up, and name anything in new that old also has.
    print(f"features: old {len(old)}, new {len(new)} (+{len(set(new) - set(old))})")
    leaked = sorted(set(add) & set(old))
    if leaked:
        print("WARNING: --add columns already in the baseline:", ",".join(leaked))
    # Same failure one step removed: a sibling of a candidate column left in the table
    # (fr vs fran/frfc, ed_dkhaf_s vs ed_dkhaf_s_eve) also sits in the baseline, so the
    # comparison is candidate-vs-candidate. Flag anything sharing an --add column's prefix.
    pref = {c.split("_")[0] for c in add}
    sib = sorted(c for c in old if c.split("_")[0] in pref)
    if sib:
        print("WARNING: baseline holds siblings of the --add columns:", ",".join(sib),
              "\n         build one variant per table, or add them too.")
    print(out.round(3).to_string(index=False))
    print(f"log loss old {ll[0]:.3f} new {ll[1]:.3f}")
    passed, why = verdict(out, miss=a.miss, green=a.green)
    print("PASS" if passed else "FAIL", why)
    if passed and why.get("red_miss_rose"):
        print(f"  NOTE: PASSES, but red miss ROSE by {why['red_miss_rose'] * 100:.2f} points "
              f"({out[(out.group == 'overall') & (out.model == 'old')].red_miss.iloc[0] * 100:.2f}"
              f" -> {out[(out.group == 'overall') & (out.model == 'new')].red_miss.iloc[0] * 100:.2f}%). "
              "The bar is max(target, baseline), so a candidate can clear it while getting worse "
              "on one of the two equal top priorities. Read the table, not the word PASS.")
    if why.get("on_red_margin"):
        print(f"  NOTE: fails on red miss alone, by {why['red_miss_over_bar'] * 100:.2f} points, "
              f"inside the measured noise floor ({RED_MISS_NOISE * 100:.1f} points). The rejection "
              "stands; the sample cannot resolve it. Record it and re-measure with more truth.")
    if a.save:
        import datetime, os
        led = out.copy()
        led.insert(0, "candidate", a.name or (",".join(add) or "baseline"))
        led.insert(1, "run_date", datetime.date.today().isoformat())
        led["table"] = os.path.basename(a.table)
        led["dropped"] = ",".join(drop)
        led["log_loss"] = [ll[0] if m == "old" else ll[1] for m in led.model]
        led["n_features"] = [len(old) if m == "old" else len(new) for m in led.model]
        led["passed"] = passed
        led["on_decided_margin"] = why.get("on_decided_margin")
        led["on_red_margin"] = why.get("on_red_margin")
        led.to_csv(a.save, mode="a", header=not os.path.exists(a.save), index=False)
        print(f"ledger += {len(led)} rows -> {a.save}")


if __name__ == "__main__":
    main()
