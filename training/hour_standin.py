"""Queue item 10b/2b: should there be a stand-in model for a missing HRRR forecast HOUR?

Measured 2026-12-23 and queued rather than shipped: me_*/mx_* are means over the four valid
times 13-16, so losing one shifts all 56 columns at once and the model is handed a number that
looks valid. Losing 4pm costs +0.040 log loss and changes 81 calls; 1pm +0.004; 2pm and 3pm are
inside noise. The beach gridpoint got a stand-in because the damage was large and the fix obvious
(drop that point's columns). Here it is not obvious: a 4pm-less model is a DIFFERENT model, and
whether it beats being fed a three-hour mean is a question, not a deduction. This answers it.

Per lost hour, all on the same 975 days:
  base -- nothing missing, clean nested cutoffs
  A    -- the shipped 146-input model fed the three-hour mean (what happens today, unnoticed)
  B    -- a stand-in TRAINED on the three-hour mean, with its own clean nested cutoffs
Arm B is only worth shipping if it beats arm A on the figure that reaches a rider -- bad days
newly called green -- and does not give away red misses to get there.

    python training/hour_standin.py --hours 16,13
"""
import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend"), os.path.join(HERE, "summer_model")]
import scoreboard as S                            # noqa: E402
import partial_outage as PO                       # noqa: E402
from wx_groups import extra_frame, fcst13, load   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dat", default="/tmp/dat")
    ap.add_argument("--table", default="/tmp/ml/f9_live.pkl")
    ap.add_argument("--hours", default="16:00", help="valid times to lose, comma separated, e.g. 16:00")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--out", default="/tmp/work/hour_standin.csv")
    a = ap.parse_args()

    df = pd.read_pickle(a.table)
    df = df[pd.to_datetime(df.date).dt.month.between(4, 9)].reset_index(drop=True)
    df["date"] = df.date.astype(str)
    cols = S.base_features(df, exclude=S.NOT_LIVE + S.BAND)
    S.check_live_inputs(cols, strict=True)
    good = df.good.values.astype(int)
    tgt = [c for c in cols if c.startswith(("me_", "mx_"))]

    raw9, rawx = load(a.dat, "lag2_hrrr", "run9"), load(a.dat, "lag2_hrrr_x", "run9")

    def rebuild(drop_vt=None):
        p, q = (raw9, rawx) if drop_vt is None else (raw9[raw9.valid_pt != drop_vt], rawx[rawx.valid_pt != drop_vt])
        f = fcst13(p).merge(extra_frame(q, "mx_"), on="date", how="outer")
        out = df[["date"]].merge(f, on="date", how="left")
        for c in tgt:
            if c not in out.columns:
                out[c] = np.nan
        return out

    ctl = rebuild()
    bad = [c for c in tgt if not np.isclose(ctl[c].values.astype(float), df[c].values.astype(float), equal_nan=True).all()]
    assert not bad, f"rebuild does not reproduce the shipped columns: {bad[:6]}"
    print(f"control: all {len(tgt)} me_/mx_ columns rebuilt identically on {len(df)} days")

    th = S.loyo_cutoffs(df, cols, a.miss, a.green)
    red, grn = th
    base = PO.heldout_degraded(df, cols)
    bst = np.where(base < red, "red", np.where(base >= grn, "green", "orange"))
    f0 = PO.figures(base, good, th)
    rows = [{"arm": "base", "hour": "-", **f0, "calls_changed": 0, "new_green_on_bad": 0, "new_red_on_good": 0}]
    print(f"base: ll {f0['log_loss']:.4f} red_miss {f0['red_miss']:.4f} green_right {f0['green_right']:.4f} "
          f"decided {f0['decided']:.4f}", flush=True)

    for vt in a.hours.split(","):
        g = rebuild(drop_vt=vt)
        deg = df.copy()
        for c in tgt:
            deg[c] = g[c].values.astype(float)
        swap = {c: pd.Series(g[c].values.astype(float)) for c in tgt}
        moved = [c for c in tgt if not np.isclose(g[c].values.astype(float), df[c].values.astype(float), equal_nan=True).all()]
        assert moved, f"dropping {vt} moved no column -- the valid time did not match the export"
        print(f"  lost {vt}: {len(moved)}/{len(tgt)} columns moved")

        def arm(label, pr):
            f = PO.figures(pr, good, th if label.startswith("A") else thB)
            t = th if label.startswith("A") else thB
            st = np.where(pr < t[0], "red", np.where(pr >= t[1], "green", "orange"))
            f["calls_changed"] = int((st != bst).sum())
            f["new_green_on_bad"] = int(((bst != "green") & (st == "green") & (good == 0)).sum())
            f["new_red_on_good"] = int(((bst != "red") & (st == "red") & (good == 1)).sum())
            rows.append({"arm": label, "hour": vt, **f})
            print(f"  {label} (lost {vt}): ll {f['log_loss']:.4f} red_miss {f['red_miss']:.4f} "
                  f"green_right {f['green_right']:.4f} decided {f['decided']:.4f} "
                  f"changed {f['calls_changed']} new_green_on_bad {f['new_green_on_bad']} "
                  f"new_red_on_good {f['new_red_on_good']}", flush=True)

        # Arm B's cutoffs are nested inside its OWN training years on the degraded columns: a
        # stand-in that only works with the intact model's lines is not a stand-in.
        # A column that only ever came from the lost hour is now empty. A stand-in would not
        # carry it at all, so arm B trains on what survives -- and the count is reported, because
        # a stand-in with far fewer inputs is a different claim.
        keep = [c for c in cols if deg[c].notna().mean() > 0.2 and deg[c].nunique(dropna=True) > 1]
        print(f"  arm B inputs: {len(keep)} of {len(cols)} "
              f"(dropped {sorted(set(cols) - set(keep))[:8]}{'...' if len(cols) - len(keep) > 8 else ''})")
        thB = S.loyo_cutoffs(deg, keep, a.miss, a.green)
        arm(f"A fed 3-hour mean", PO.heldout_degraded(df, cols, swap))
        arm(f"B stand-in trained without {vt}", PO.heldout_degraded(deg, keep))

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 240)
    print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        out.to_csv(a.out, index=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
