"""Second control: can PLAIN REGULARISATION on the baseline pool buy the same log-loss gain?

The 12-20 calibration check found the live model over-confident from 50% up (+0.130 in the
0.7-0.8 band). Adding 111 rows -- even with scrambled labels -- acts as a regulariser against
exactly that. So before crediting the recovered days with the log-loss gain, ask whether a
hyperparameter on the ORIGINAL 975 days buys it for free. If it does, the days are not what
is doing the work.
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import log_loss
from scoreboard import BAND, NOT_LIVE, PARAMS, base_features, score
import more_days
from more_days import in_season

base = in_season(pd.read_pickle("/tmp/ml/f9_base_dwp.pkl"))
cols = [c for c in base_features(base, exclude=NOT_LIVE + BAND)]
good = base.good.values.astype(int)
print(f"{len(cols)} features, {len(base)} days — baseline pool only, varying regularisation\n", flush=True)

grid = [dict(PARAMS),
        dict(PARAMS, l2_regularization=5.0),
        dict(PARAMS, l2_regularization=20.0),
        dict(PARAMS, min_samples_leaf=60),
        dict(PARAMS, max_iter=150),
        dict(PARAMS, max_depth=3),
        dict(PARAMS, learning_rate=0.03, max_iter=400),
        dict(PARAMS, l2_regularization=10.0, min_samples_leaf=50, max_depth=3)]
rows = []
for p in grid:
    more_days.PARAMS = p                      # heldout() reads PARAMS off the module global
    pr, red, grn = more_days.heldout(base, base, cols, 0.06, 0.94)
    s = score(pr, good, (red, grn), np.ones(len(base), bool))
    s["log_loss"] = log_loss(good, np.clip(pr, 1e-6, 1 - 1e-6))
    s["params"] = ", ".join(f"{k}={v}" for k, v in p.items() if PARAMS.get(k) != v) or "live PARAMS"
    rows.append(s)
    print(f"  {s['params']:52s} ll {s['log_loss']:.4f} red {s['red_miss']:.3f} "
          f"green {s['green_right']:.3f} dec {s['decided']:.3f}", flush=True)
df = pd.DataFrame(rows)[["params", "red_miss", "green_right", "decided", "right", "log_loss"]]
print()
print(df.round(4).to_string(index=False))
