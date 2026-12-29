"""When it will start, which reds deserve a second look, and winter south wind (user, 2026-12-23).

    "not every day is good till later in the day but these are the days you can miss because you think there is no
     wind and then you check and it picked up later in day and you could have gone"

These lines sit BESIDE the call. They never change a summer green, yellow or red.
Start = the first full hour at 16.7 mph, from 10am. Every figure shown comes from the bundle's held-out tests.
Trainer: training/train_timing.py. Studies: training/timing.py, training/winter_south.py. Off switch: WADDELL_TIMING=off.
"""
import math
import os

import numpy as np

from . import hybrid
from .models import EXPERTS_ONLY

FILE = os.path.join(os.path.dirname(__file__), "timing.joblib")
ON = os.environ.get("WADDELL_TIMING", "on") == "on"
PREFIX = {"nine": "", "evening": "ev_", "early": "a5_"}
# The same rider-written warning as the SW call, without its "SSW/SW" opening: these days are mostly SSE.
SOUTH_SAFETY = "Experts only: storm wind from the south. " + EXPERTS_ONLY.split(". ", 1)[1]
PTS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
_M = None


def bundle():
    global _M
    if _M is None and os.path.exists(FILE):
        import joblib
        _M = joblib.load(FILE)
    return _M or {}


def clock(h):
    m = int(round((h % 1) * 60)); H = int(h)
    return f"{(H - 1) % 12 + 1}{f':{m:02d}' if m else ''}{'am' if H < 12 else 'pm'}"


def start(kind, feats, status, avg):
    """{lo, hi, look, text} or None. avg: the averaged chance 0-1 (hybrid), None when a forecast run is missing."""
    B = bundle().get(kind)
    if not ON or not B or not status or not hybrid._has(feats, "me_waddell_off_nw_mean" if kind == "nine" else "e_waddell_off_nw_mean"):
        return None
    row = {k: hybrid._f(v) for k, v in feats.items()} if kind == "nine" else {"doy": hybrid._f(feats["doy"]), **hybrid.run_row(PREFIX[kind], feats)}
    p = float(B["model"].predict(hybrid.tidy(np.array([[row.get(c, np.nan) for c in B["columns"]]], float)))[0])
    a, b = B["spread"][int(np.digitize(p, B["bins"]))]
    lo, hi = max(math.floor((p + a) * 2) / 2, 10.0), min(math.ceil((p + b) * 2) / 2, 19.0)
    look = None if status != "red" or avg is None else bool(avg >= B["look"])
    return {"lo": lo, "hi": hi, "look": look, "text": words(status, lo, hi, look, B["test"])}


def words(status, lo, hi, look, T):
    span = f"by {clock(hi)}" if lo <= 10 else f"between {clock(lo)} and {clock(hi)}"
    if status == "green":
        return f"Likely starts {span}."
    if status == "orange":
        return f"If it comes, it most likely starts {span}."
    if look:
        again = "" if lo < 12 else f" Look again around {clock(lo)}."
        return (f"Don't write it off yet: about 1 in {round(T['look_days'] / T['look_good'])} days like this still turned good, "
                f"usually starting {span}.{again}")
    if look is False:
        return f"A firm no: only {T['red_good'] - T['look_good']} of {T['red_days'] - T['look_days']} past days like this turned good."
    return None


def still_ahead(t, hour):
    """This morning's estimate, for the afternoon page, while its window is open."""
    if not t or hour >= t["hi"] - .5 or t["look"] is False:
        return None
    return f"This morning's estimate: starts {'by' if hour >= t['lo'] else 'between ' + clock(t['lo']) + ' and'} {clock(t['hi'])}."


# ---------------------------------------------------------------- winter south wind
def south(d, eve, run9=None):
    """{status, chance, kind, dir_deg, mph}: 2+ windy hours from the south at the Bluff. "green" = likely; the page never
    shows it as green, because south wind at Waddell is for experts. eve / run9: hybrid.winter_block()."""
    k, r, pre = ("south_day", run9, "w9_") if run9 else ("south_eve", eve, "w0_")
    B = bundle().get(k)
    if not ON or not B or not r or not hybrid._has(r, pre + "e_waddell_off_nw_mean"):
        return None
    p = hybrid._avg(B["members"], {"doy": float(d.timetuple().tm_yday), **r})
    nw, x, spd = (hybrid._f(r.get(pre + "e_waddell_" + n)) for n in ("nw_mean", "x_mean", "spd_mean"))
    deg = None if math.isnan(nw) or math.isnan(x) else round((315 + math.degrees(math.atan2(x, nw))) % 360)
    return {"status": "red" if p < B["red"] else "green" if p >= B["green"] else "orange", "raw": round(p * 100, 1), "kind": k[6:],
            "chance": round(float(np.interp(p, *B["calib"])) * 100), "dir_deg": deg, "mph": None if math.isnan(spd) else round(spd * 1.15078)}


def south_info(r):
    """The extra information for a likely south day, in short sentences."""
    P, T = bundle()["south_past"], bundle()["south_" + r["kind"]]["test"]
    fc = "" if r["dir_deg"] is None or r["mph"] is None else f"HRRR forecast for 1–4pm: about {r['mph']} mph from the {PTS[round(r['dir_deg'] / 22.5) % 16]}. "
    return (fc + f"On {P['days']} past south days the Bluff was usually windy by {clock(round(P['start'] * 2) / 2)}, for about {P['hours']:.0f} hours, "
            f"peaking near {P['peak']:.0f} mph. The offshore buoy read 10 ft or more on {P['wave_10']} of {P['wave_days']} with a reading, and on {P['swing']} of {P['days']} the wind "
            f"swung west to northwest later that day, usually around {clock(round(P['swing_h']))}. That is wind speed only: it does not say the day was rideable.",
            f"5 winters: {T['right']} of {T['likely']} south calls right · missed {T['missed']} of {T['days']} south days.")
