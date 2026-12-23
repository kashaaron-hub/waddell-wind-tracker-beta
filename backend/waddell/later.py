"""Will it still turn on today? The call from 12:30 until an hour before sunset, whenever it is not blowing.

Before 2026-12-22 the 9am model's call was dropped at 12:30 and the page fell back to the station rules' live
status, which shows "not enough wind" in red whether or not wind is coming: held out, it was red on 82% of the
quiet moments that still had a session ahead. This model is red on 6% of them and its greens are right 95% of
the time. Live wind still outranks it. Test: training/later.py. Bundle: training/train_later.py.
"""
import os

import numpy as np

FILE = os.path.join(os.path.dirname(__file__), "later.joblib")
_M = None
WORDS = {"green": "likely on later today", "orange": "could still turn on", "red": "unlikely for the rest of today"}


def bundle():
    global _M
    if _M is None and os.path.exists(FILE):
        import joblib
        _M = joblib.load(FILE)
    return _M


def _num(v):
    return np.nan if v is None else float(v)


def call(now_feats, feats9, hour):
    """{status, chance, raw, variant, missing} or None when there is nothing live to go on.

    now_feats: nowcast.features() output. feats9: the 9am model's inputs for today, or None."""
    M = bundle()
    if not M or not now_feats:
        return None
    row = {"now_" + k: _num(v) for k, v in now_feats.items() if k not in ("h", "doy")}
    if not any(k.endswith("_spd") and v == v for k, v in row.items()):
        return None
    day = {k: _num(v) for k, v in (feats9 or {}).items()}
    # Both HRRR blocks gone means the 9am inputs never really arrived: use the model trained without them.
    name = "full" if day.get("me_waddell_off_nw_mean", np.nan) == day.get("me_waddell_off_nw_mean", np.nan) else "live"
    v = M["variants"][name]
    row = {**day, **row, "h": float(hour)}
    x = np.array([[row.get(c, np.nan) for c in v["columns"]]], float)
    p = float(v["model"].predict_proba(x)[0, 1])
    red, green = v["cuts"][int(np.digitize(hour, M["bands"]))]
    return {"status": "red" if p < red else "green" if p >= green else "orange", "raw": round(p * 100, 1),
            "chance": round(float(np.interp(p, *v["calib"])) * 100), "variant": name,
            "missing": int(np.isnan(x).sum()), "of": len(v["columns"])}


def record(variant):
    t = ((bundle() or {}).get("variants") or {}).get(variant, {}).get("test")
    if not t:
        return None
    return (f"6 seasons, when it is not blowing yet: {t['green_right'] * 100:.0f}% of \"likely later\" calls were right · "
            f"says unlikely on {t['red_miss'] * 100:.0f}% of the times wind was still coming.")
