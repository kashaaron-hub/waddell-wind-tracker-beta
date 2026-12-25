"""Last evening's pressure gradients as inputs to the EVENING-BEFORE call (WWF-NDF-2).

From research the user brought in on 2026-12-25 (Godsey / WindWhys, Mar-Oct 2026). Its one rule
with a number behind it: a strong coastal NW gradient (ACV-SFO >= 3 mb) with pressure HIGHER inland
than at SFO (SFO-WMC < 0) means the onshore push is missing and the coast can shut down. On the
Bluff, six seasons, that split is 80.3% good against 40.3% and holds in 6 of 6 years -- but it adds
nothing to the 9am model, which already has both gradients. The source names the place it has not
been tried, and it is the right one: **the evening call reads no pressure observation at all.**

The 8pm readings are dated to the day they were TAKEN, so the row for target day d reads d-1.
Nothing here can see day d: asserted, not assumed.

    python training/eve_pressure.py --arm raw      # acv_sfo_8pm, sfo_wmc_8pm
    python training/eve_pressure.py --arm warn     # the conjunction, as a flag
    python training/eve_pressure.py --arm both
    python training/eve_pressure.py --arm raw --null 12
"""
import argparse, os, sys
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "summer_model")]
from scoreboard import base_features, day_types, loyo, loyo_cutoffs, score, verdict  # noqa: E402

MISS, GREEN = 0.06, 0.94
ARMS = {"raw": ["acv_sfo_8pm_mb", "sfo_wmc_8pm_mb"],
        "warn": ["ww_low_eve"],
        "both": ["acv_sfo_8pm_mb", "sfo_wmc_8pm_mb", "ww_low_eve"]}


def prev_evening(dat, dates):
    """Each target day's PREVIOUS evening, by date arithmetic on the measurement day."""
    mo = pd.concat([pd.read_csv(f"{dat}/{y}_morning.csv") for y in range(2021, 2027)], ignore_index=True)
    mo["date"] = pd.to_datetime(mo.date)
    mo = mo.set_index("date")
    rows = []
    for ds in dates:
        d = pd.Timestamp(ds) - timedelta(days=1)
        r = mo.loc[d] if d in mo.index else None
        acv = None if r is None else r.get("acv_sfo_8pm_mb")
        wmc = None if r is None else r.get("sfo_wmc_8pm_mb")
        rows.append({"date": ds, "acv_sfo_8pm_mb": acv, "sfo_wmc_8pm_mb": wmc,
                     "ww_low_eve": np.nan if (pd.isna(acv) or pd.isna(wmc)) else float(acv >= 3 and wmc < 0)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="/tmp/ml/eve.pkl")
    ap.add_argument("--dat", default="/tmp/dat")
    ap.add_argument("--arm", default="raw", choices=sorted(ARMS))
    ap.add_argument("--null", type=int, default=0, help="column-matched random-column seeds")
    a = ap.parse_args()

    df = pd.read_pickle(a.table).reset_index(drop=True)
    df["date"] = df.date.astype(str)
    old = [c for c in base_features(df, exclude=["prev_good"]) if c.startswith("e_")] + ["doy"]
    add = ARMS[a.arm]
    pe = prev_evening(a.dat, df.date.tolist())
    assert list(pe.date) == list(df.date)
    d = df.join(pe.drop(columns=["date"]))
    for c in add:
        assert c not in old, f"{c} already in the evening baseline"
    print(f"days {len(d)}  evening inputs {len(old)}  + {add}")
    blank = {c: int(d[c].isna().sum()) for c in add}
    print("  blank on:", blank)
    # 2026-12-25: the first run of this script read a pre-export copy of /tmp/dat and every
    # candidate column came back blank on all 1,086 days. base_features() would have dropped them
    # and the comparison would have been baseline-against-baseline. Fail loudly instead.
    for c, n in blank.items():
        assert n < 0.5 * len(d), (f"{c} is blank on {n} of {len(d)} days -- is --dat current? "
                                  "Re-extract the data branch before measuring anything.")

    good = d.good.values.astype(int)
    groups = {"overall": np.ones(len(d), bool), **day_types(d)}
    groups.update({f"year {y}": (d.year == y).values for y in sorted(d.year.unique())})

    def run(cols, tag, quiet=False):
        pr = loyo(d, cols)
        th = loyo_cutoffs(d, cols, MISS, GREEN)
        s = score(pr, good, th, groups["overall"])
        s["log_loss"] = log_loss(good, pr)
        if not quiet:
            print(f"{tag:10s} red_miss {s['red_miss']*100:5.2f}  green_right {s['green_right']*100:5.2f}"
                  f"  decided {s['decided']*100:5.2f}  right {s['right']*100:5.2f}  ll {s['log_loss']:.4f}", flush=True)
        return pr, th, s

    pa, ta, _ = run(old, "baseline")
    pb, tb, _ = run(old + add, a.arm)
    rows = []
    for name, m in groups.items():
        for label, pr, th in (("old", pa, ta), ("new", pb, tb)):
            rows.append({"group": name, "model": label, **score(pr, good, th, m)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print(out.round(3).to_string(index=False))
    passed, why = verdict(out, miss=MISS, green=GREEN)
    print("PASS" if passed else "FAIL", why)

    if a.null:
        print(f"\ncolumn-matched null, {len(add)} random column(s), {a.null} seeds")
        res = []
        for seed in range(a.null):
            rng = np.random.default_rng(seed)
            dd = d.copy()
            ncols = [f"noise{i}" for i in range(len(add))]
            for c in ncols:
                dd[c] = rng.normal(size=len(dd))
            pr = loyo(dd, old + ncols)
            th = loyo_cutoffs(dd, old + ncols, MISS, GREEN)
            s = score(pr, good, th, groups["overall"]); s["log_loss"] = log_loss(good, pr)
            res.append(s)
            print(f"  seed {seed:2d}  red_miss {s['red_miss']*100:5.2f}  green_right {s['green_right']*100:5.2f}"
                  f"  decided {s['decided']*100:5.2f}  ll {s['log_loss']:.4f}", flush=True)
        r = pd.DataFrame(res)
        for c in ("red_miss", "green_right", "decided", "log_loss"):
            m = 1 if c == "log_loss" else 100
            print(f"  NULL {c:12s} {r[c].min()*m:.3f} to {r[c].max()*m:.3f}  mean {r[c].mean()*m:.3f}")


if __name__ == "__main__":
    main()
