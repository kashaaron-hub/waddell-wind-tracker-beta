"""The new 9am model (live inputs + 13-point forecast block) under real outages: fed blanks as it would
be live, against a stand-in trained without the dead input. Replaces the abandoned outage_twin run.
    python training/outage_fallback.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wx_perturb_base import t, C, G  # noqa: E402
from scoreboard import PARAMS, loyo, loyo_cutoffs, score  # noqa: E402
from input_value_map import fit_folds, predict, ll  # noqa: E402
g = t.good.values.astype(int); one = np.ones(len(t), bool)
morn = [c for c in C if (c.startswith("h_") and c != "h_eve_nw_mean") or c.startswith("me_")]
OUT = {"HRRR completely down": morn + ["h_eve_nw_mean"], "HRRR morning run missing": morn,
       "inland airports": G["inland_heat"] + ["grad", "grad_trend", "grad_mry", "grad_sfo_mod", "grad_sfo_sjc", "grad_mry_sns"],
       "every airport": G["inland_heat"] + G["coast_wind"] + G["gradients"], "fog satellite": G["fog"], "buoys": G["buoys"]}
ms = fit_folds(t, C); th = loyo_cutoffs(t, C, .06, .94)
f = lambda s: f"red miss {100*s['red_miss']:.1f} greens right {100*s['green_right']:.1f} decided {100*s['decided']:.1f}"
p = predict(ms, t, C); print(f"{'nothing missing':26s} ll {ll(p,g).mean():.3f} {f(score(p,g,th,one))}", flush=True)
for n, b in OUT.items():
    p = predict(ms, t, C, blank=b); print(f"{n:26s} fed blanks ll {ll(p,g).mean():.3f} {f(score(p,g,th,one))}", flush=True)
    k = [c for c in C if c not in b]; p = loyo(t, k); print(f"{'':26s} stand-in   ll {ll(p,g).mean():.3f} {f(score(p,g,loyo_cutoffs(t,k,.06,.94),one))}", flush=True)
