"""If the waddell HRRR gridpoint alone fails, what should the model do?

Arm A: what happens today -- the full 146-input model fed blanks for the 6 me_waddell_* /
       mx_*coast columns that depend on it (hrrr_fallback does not notice).
Arm B: route to the shipped `no_morning_run` stand-in (69 inputs, no me_* at all).
Arm C: a stand-in that drops only the waddell-point columns and keeps the other 12 points.
All three scored on the same 975 days with their own clean nested cutoffs.
"""
import os, sys
import numpy as np, pandas as pd, joblib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend"), os.path.join(HERE, "summer_model")]
import scoreboard as S                      # noqa: E402
import partial_outage as PO                 # noqa: E402
from wx_groups import extra_frame, fcst13, load  # noqa: E402

MISS, GREEN = 0.06, 0.94
df = pd.read_pickle("/tmp/ml/f9_live.pkl")
df = df[pd.to_datetime(df.date).dt.month.between(4, 9)].reset_index(drop=True)
df["date"] = df.date.astype(str)
cols = S.base_features(df, exclude=S.NOT_LIVE + S.BAND)
S.check_live_inputs(cols, strict=True)
good = df.good.values.astype(int)

raw9, rawx = load("/tmp/dat", "lag2_hrrr", "run9"), load("/tmp/dat", "lag2_hrrr_x", "run9")
a, b = raw9[raw9.point != "waddell"], rawx[rawx.point != "waddell"]
f = fcst13(a).merge(extra_frame(b, "mx_"), on="date", how="outer")
g = df[["date"]].merge(f, on="date", how="left")
tgt = [c for c in cols if c.startswith(("me_", "mx_"))]
for c in tgt:
    if c not in g.columns:
        g[c] = np.nan
hit = [c for c in tgt if not np.isclose(g[c].values.astype(float), df[c].values.astype(float), equal_nan=True).all()]
print("columns the waddell point feeds:", hit)

nmr = joblib.load(os.path.join(HERE, "..", "backend", "waddell", "summer_ml.joblib"))["fallbacks"]["no_morning_run"]["columns"]
nmr = [c for c in nmr if c in df.columns]
keep = [c for c in cols if c not in hit]
print(f"arm B uses {len(nmr)} inputs, arm C uses {len(keep)}")

rows = []
def run(label, use_cols, swap=None):
    th = S.loyo_cutoffs(df, use_cols, MISS, GREEN)
    pr = PO.heldout_degraded(df, use_cols, swap)
    f = PO.figures(pr, good, th)
    red, grn = th
    stat = np.where(pr < red, "red", np.where(pr >= grn, "green", "orange"))
    f["green_on_bad"] = int(((stat == "green") & (good == 0)).sum())
    f["red_on_good"] = int(((stat == "red") & (good == 1)).sum())
    rows.append({"arm": label, "inputs": len(use_cols), **f})
    print(f"  {label}: ll {f['log_loss']:.4f} red_miss {f['red_miss']:.4f} green_right {f['green_right']:.4f} "
          f"decided {f['decided']:.4f} green_on_bad {f['green_on_bad']}", flush=True)

run("base (nothing missing)", cols)
run("A: full model, waddell point blank", cols, {c: pd.Series(g[c].values.astype(float)) for c in hit})
run("B: no_morning_run stand-in", nmr)
run("C: stand-in without the waddell point", keep)

out = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print()
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
out.to_csv("/tmp/work/waddell_point.csv", index=False)
