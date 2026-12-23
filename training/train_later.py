"""Train backend/waddell/later.joblib: will it still turn on today? See training/later.py for the test.

    python training/train_later.py
Two variants: "full" (live stations + the 9am model's inputs) and "live" (stations only), which answers when
the 9am inputs never arrived.
"""
import os, sys
import joblib, numpy as np
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from later import H, M, P, cut, heldout, rules, table  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend", "waddell", "later.joblib")
t, now, day, _ = table()
y, est = t.later.values, rules(t)[1]
q = ~(est >= M.GO_MPH)                      # not already showing live wind, or no estimate at all
band = np.digitize(t.h, [14, 16])
V = {}
for name, cols in (("full", now + day), ("live", now)):
    p, st = heldout(t, cols, quiet=q)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.99).fit(p[q], y[q])
    test = {"green_right": float(y[q & (st == "green")].mean()), "red_miss": float((st[q & (y == 1)] == "red").mean()), "decided": float((st[q] != "orange").mean())}
    V[name] = {"model": H(**P).fit(t[cols].values.astype(float), y), "columns": cols, "test": test,
               "cuts": [list(map(float, cut(p[q & (band == b)], y[q & (band == b)]))) for b in range(3)],
               "calib": [iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()]}
    print(name, len(cols), test, V[name]["cuts"], flush=True)
joblib.dump({"variants": V, "bands": [14, 16], "trained_on": f"{t.date.min()}..{t.date.max()} ({t.date.nunique()} days, every half hour 12:30-18:30)",
             "target": "at least one more rideable hour (16.7 mph) before 19:30"}, OUT, compress=3)
print(os.path.getsize(OUT) // 1024, "KB")
