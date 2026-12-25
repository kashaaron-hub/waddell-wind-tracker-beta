"""Column-value null: what do the figures do when marine_layer_ft holds NONSENSE?

Not an --add/--drop null. One existing column's values are shuffled across days (keeping its own
marginal distribution), everything else held, same nested cutoffs. If the repaired column and the
broken one both sit inside this spread, the column carries nothing either way.
"""
import sys
import numpy as np, pandas as pd
sys.path[:0] = ["training"]
from depth_repair import load
from scoreboard import BAND, NOT_LIVE, base_features, day_types, loyo, loyo_cutoffs, score
from sklearn.metrics import log_loss

MISS, GREEN = 0.06, 0.94
t = load()
cols = base_features(t, exclude=BAND + NOT_LIVE + ["depth_fix", "sounding_status"])
good = t.good.values.astype(int)
ov = np.ones(len(t), bool)


def run(vals, tag):
    X = t[cols].copy()
    X["marine_layer_ft"] = vals
    d = t[["date", "year", "good"]].join(X)
    pr = loyo(d, cols)
    th = loyo_cutoffs(d, cols, MISS, GREEN)
    s = score(pr, good, th, ov)
    s["log_loss"] = log_loss(good, pr)
    s["tag"] = tag
    print(f"{tag:12s} red_miss {s['red_miss']*100:5.2f}  green_right {s['green_right']*100:5.2f}"
          f"  decided {s['decided']*100:5.2f}  right {s['right']*100:5.2f}  ll {s['log_loss']:.4f}", flush=True)
    return s

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 24
rows = [run(t.marine_layer_ft.values, "BROKEN"), run(t.depth_fix.values, "REPAIRED")]
base = t.marine_layer_ft.values
for seed in range(SEEDS):
    rng = np.random.default_rng(seed)
    rows.append(run(rng.permutation(base), f"shuffled {seed}"))
df = pd.DataFrame(rows)
sh = df[df.tag.str.startswith("shuffled")]
print(f"\nSHUFFLED SPREAD ({SEEDS} seeds)")
for c in ("red_miss", "green_right", "decided", "right", "log_loss"):
    m = 1 if c == "log_loss" else 100
    print(f"  {c:12s} {sh[c].min()*m:.3f} to {sh[c].max()*m:.3f}   mean {sh[c].mean()*m:.3f}")
df.to_csv("/tmp/depth_null.csv", index=False)
