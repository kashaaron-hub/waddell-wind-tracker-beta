"""Queue item 10b step 2: what a PARTIAL outage of an averaged input does to the shipped model.

The input value map (2026-12-22) blanked whole input groups. That is not how an outage of an
averaged feature actually arrives. `dwp_valley` is a nanmean over five inland ASOS stations
(KSAC, KMOD, KLVK, KSJC, KSNS) and is the ONLY cross-station observation mean in the live
feature set -- the per-station dewpoints are not model inputs. So when one station stops
reporting, the column does not blank: it SHIFTS to the mean of whoever is left, and the model
is handed a number that looks perfectly valid. The 2026-12-19 dewpoint note flagged exactly
this and nobody had measured it.

The test is the shipped arrangement, not a refit: the model is trained on CLEAN training years
and the degraded values are fed at predict time only. The cutoffs are the clean nested ones,
because at deploy time the lines are already drawn -- re-deriving them under the outage would
hide the damage.

Three arms per station:
  shift   -- the station is dropped from the mean (what really happens today)
  blank   -- dwp_valley goes NaN when that station is missing (what graceful degradation would do)
  base    -- nothing missing

Usage:
  python training/partial_outage.py --table /tmp/ml/f9_live.pkl --stations /tmp/work/dwp_stations.pkl \
      --miss 0.06 --green 0.94
"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scoreboard as S  # noqa: E402

VALLEY = ("KSAC", "KMOD", "KLVK", "KSJC", "KSNS")


def heldout_degraded(df, cols, swap=None):
    """Each year predicted by a model trained on the OTHER years' clean data.

    swap: {column: Series aligned to df.index} applied to the held-out rows at predict time only.
    """
    pr = np.zeros(len(df))
    for y in df.year.unique():
        tr, te = (df.year != y).values, (df.year == y).values
        m = HistGradientBoostingClassifier(**S.PARAMS).fit(df.loc[tr, cols], df.loc[tr, "good"])
        X = df.loc[te, cols].copy()
        for c, v in (swap or {}).items():
            X[c] = v[te].values
        pr[te] = m.predict_proba(X)[:, 1]
    return pr


def figures(pr, good, th):
    m = np.ones(len(good), bool)
    f = S.score(pr, good, th, m)
    f["log_loss"] = log_loss(good, pr)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--stations", required=True, help="per-station dewpoints from dewpoint_features.build")
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    df = pd.read_pickle(a.table)
    lo, hi = map(int, a.months.split("-"))
    df = df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)
    cols = S.base_features(df, exclude=S.NOT_LIVE + S.BAND)
    S.check_live_inputs(cols, strict=True)

    st = pd.read_pickle(a.stations)
    st["date"] = st.date.astype(str)
    j = df[["date"]].copy(); j["date"] = j.date.astype(str)
    st = j.merge(st, on="date", how="left").reset_index(drop=True)
    assert len(st) == len(df), "station table did not align to the scored days"
    per = {s: st[f"dwp_{s}"].values.astype(float) for s in VALLEY}
    full = np.nanmean(np.vstack([per[s] for s in VALLEY]), axis=0)
    shipped = df["dwp_valley"].values.astype(float)
    ok = np.isclose(full, shipped, equal_nan=True)
    assert ok.all(), f"rebuilt dwp_valley differs from the shipped column on {int((~ok).sum())} days"
    print(f"control: dwp_valley rebuilt from the five stations matches the shipped column on all {len(df)} days")

    good = df.good.values.astype(int)
    th = S.loyo_cutoffs(df, cols, a.miss, a.green)
    base = heldout_degraded(df, cols)
    rows = [{"arm": "base", "station": "-", "days_changed": 0, **figures(base, good, th)}]
    red, grn = th
    bstat = np.where(base < red, "red", np.where(base >= grn, "green", "orange"))

    for s in VALLEY:
        rest = [x for x in VALLEY if x != s]
        with np.errstate(all="ignore"):
            shift = np.nanmean(np.vstack([per[x] for x in rest]), axis=0)
        # blank arm: dwp_valley goes NaN on the days that station actually had data (i.e. the
        # days a real outage would change), and is left alone on days it was already missing.
        blank = np.where(np.isnan(per[s]), shipped, np.nan)
        changed = int((~np.isclose(shift, shipped, equal_nan=True)).sum())
        for arm, v in (("shift", shift), ("blank", blank)):
            pr = heldout_degraded(df, cols, {"dwp_valley": pd.Series(v)})
            f = figures(pr, good, th)
            stat = np.where(pr < red, "red", np.where(pr >= grn, "green", "orange"))
            f["flips"] = int((stat != bstat).sum())
            f["bad_flips"] = int((((bstat == "green") & (stat == "red"))
                                  | ((bstat == "red") & (stat == "green"))).sum())
            f["new_red_on_good"] = int(((bstat != "red") & (stat == "red") & (good == 1)).sum())
            f["new_green_on_bad"] = int(((bstat != "green") & (stat == "green") & (good == 0)).sum())
            rows.append({"arm": arm, "station": s, "days_changed": changed, **f})
        print(f"  {s}: done", flush=True)

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print()
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if a.out:
        out.to_csv(a.out, index=False)
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
