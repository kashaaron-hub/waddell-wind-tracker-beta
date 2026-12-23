"""Partial HRRR outage: one missing forecast hour, fed to the shipped 9am model.

Companion to training/partial_outage.py. The input value map (2026-12-22) says HRRR forecast
wind is the ONE input group worth more than refit noise, and blanking it whole costs +0.306 log
loss -- which is why the stand-in models were built. But a whole-run outage is the rare case.
The common one is a missing or corrupt forecast HOUR: me_*/mx_* are means over the four valid
times 13-16, so losing one shifts every one of those columns to the mean of the remaining three
and hands the model a number that looks valid. Same arrangement as partial_outage.py: clean
model, clean nested cutoffs, degradation at predict time only.
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend"), os.path.join(HERE, "summer_model")]
import scoreboard as S                      # noqa: E402
import partial_outage as PO                 # noqa: E402
from wx_groups import extra_frame, fcst13, load   # noqa: E402

MISS, GREEN = 0.06, 0.94
DAT = "/tmp/dat"

df = pd.read_pickle("/tmp/ml/f9_live.pkl")
df = df[pd.to_datetime(df.date).dt.month.between(4, 9)].reset_index(drop=True)
df["date"] = df.date.astype(str)
cols = S.base_features(df, exclude=S.NOT_LIVE + S.BAND)
S.check_live_inputs(cols, strict=True)
good = df.good.values.astype(int)

raw9 = load(DAT, "lag2_hrrr", "run9")
rawx = load(DAT, "lag2_hrrr_x", "run9")
VTS = sorted(raw9.valid_pt.unique())
print("valid times in the morning run:", VTS)
PTS = sorted(raw9.point.unique())
print(f"{len(PTS)} points:", PTS)


def rebuild(drop_vt=None, drop_pt=None):
    a, b = raw9, rawx
    if drop_vt:
        a, b = a[a.valid_pt != drop_vt], b[b.valid_pt != drop_vt]
    if drop_pt:
        a, b = a[a.point != drop_pt], b[b.point != drop_pt]
    f = fcst13(a).merge(extra_frame(b, "mx_"), on="date", how="outer")
    out = df[["date"]].merge(f, on="date", how="left")
    # a dropped point makes its own columns vanish from the block; a real outage blanks them
    for c in cols:
        if c.startswith(("me_", "mx_")) and c not in out.columns:
            out[c] = np.nan
    return out


# control: rebuilding with nothing dropped must reproduce the shipped columns
ctl = rebuild()
tgt = [c for c in cols if c.startswith(("me_", "mx_"))]
print(f"{len(tgt)} me_/mx_ columns in the live set")
bad = [c for c in tgt if not np.isclose(ctl[c].values.astype(float),
                                        df[c].values.astype(float), equal_nan=True).all()]
assert not bad, f"rebuild does not reproduce the shipped columns: {bad[:6]}"
print(f"control: all {len(tgt)} me_/mx_ columns rebuilt identically on {len(df)} days")

th = S.loyo_cutoffs(df, cols, MISS, GREEN)
red, grn = th
base = PO.heldout_degraded(df, cols)
bstat = np.where(base < red, "red", np.where(base >= grn, "green", "orange"))
rows = [{"arm": "base", "lost": "-", **PO.figures(base, good, th), "flips": 0, "bad_flips": 0}]
print(f"base: log loss {rows[0]['log_loss']:.4f} red_miss {rows[0]['red_miss']:.4f} "
      f"green_right {rows[0]['green_right']:.4f} decided {rows[0]['decided']:.4f}", flush=True)

arms = [("hour", v) for v in VTS] + [("point", p) for p in ("waddell", "waddell_off", "b46012", "sjc")]
for kind, name in arms:
    g = rebuild(drop_vt=name if kind == "hour" else None,
                drop_pt=name if kind == "point" else None)
    swap = {c: pd.Series(g[c].values.astype(float)) for c in tgt}
    moved = sum(int((~np.isclose(g[c].values.astype(float), df[c].values.astype(float),
                                 equal_nan=True)).any()) for c in tgt)
    pr = PO.heldout_degraded(df, cols, swap)
    f = PO.figures(pr, good, th)
    stat = np.where(pr < red, "red", np.where(pr >= grn, "green", "orange"))
    f["flips"] = int((stat != bstat).sum())
    f["bad_flips"] = int((((bstat == "green") & (stat == "red"))
                          | ((bstat == "red") & (stat == "green"))).sum())
    f["new_red_on_good"] = int(((bstat != "red") & (stat == "red") & (good == 1)).sum())
    f["new_green_on_bad"] = int(((bstat != "green") & (stat == "green") & (good == 0)).sum())
    rows.append({"arm": f"lost {kind}", "lost": name, "cols_moved": moved, **f})
    print(f"  lost {kind} {name}: {moved}/{len(tgt)} cols moved, log loss {f['log_loss']:.4f}, "
          f"flips {f['flips']}, bad {f['bad_flips']}", flush=True)

out = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print()
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
out.to_csv("/tmp/work/hrrr_outage.csv", index=False)
