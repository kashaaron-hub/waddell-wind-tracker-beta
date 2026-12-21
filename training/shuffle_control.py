"""Control for the more-days result: are the 111 recovered days INFORMATION, or just rows?

Re-runs the candidate pool with the labels of the RECOVERED days only shuffled (within year).
If the gain survives, it is not information -- it is regularisation from extra rows, and the
honest claim would be "the model is over-fitting", not "these days help".
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import log_loss
from scoreboard import BAND, NOT_LIVE, base_features, score
from more_days import heldout, in_season, per_year

base = in_season(pd.read_pickle("/tmp/ml/f9_base_dwp.pkl"))
plus = in_season(pd.read_pickle("/tmp/ml/f9_plus.pkl"))
cols = [c for c in base_features(base, exclude=NOT_LIVE + BAND) if c in plus.columns]
good = base.good.values.astype(int)
years = base.year.values.astype(int)
extra = sorted(set(plus.date) - set(base.date))
print(f"{len(cols)} features, {len(base)} eval days, {len(extra)} recovered days", flush=True)

rows = []
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    p = plus.copy()
    m = p.date.isin(extra).values
    rng = np.random.default_rng(seed)
    for y in sorted(p.loc[m, "year"].unique()):          # shuffle within year
        sel = (m & (p.year == y).values)
        v = p.loc[sel, "good"].values.copy()
        rng.shuffle(v)
        p.loc[sel, "good"] = v
    pr, red, grn = heldout(p, base, cols, 0.06, 0.94)
    s = score(pr, good, (red, grn), np.ones(len(base), bool))
    s["log_loss"] = log_loss(good, np.clip(pr, 1e-6, 1 - 1e-6))
    s["seed"] = seed
    rows.append(s)
    print(f"  seed {seed}: red_miss {s['red_miss']:.3f} green {s['green_right']:.3f} "
          f"dec {s['decided']:.3f} right {s['right']:.3f} ll {s['log_loss']:.4f}", flush=True)

df = pd.DataFrame(rows)
print("\nSHUFFLED-LABEL recovered days (the floor for 'more rows'):")
for c in ("red_miss", "green_right", "decided", "right", "log_loss"):
    print(f"  {c:12s} {df[c].min():.4f} .. {df[c].max():.4f}   mean {df[c].mean():.4f}")
