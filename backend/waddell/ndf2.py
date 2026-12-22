"""WWF-NDF-2: the trained evening next-day model.

Approved by the user 2026-12-22 to replace WWF-NDF-1's hand-set formula as the evening call, with
NDF-1 kept logging alongside. Scored in claude/evening-model-2026-12-22.md; perturbation test in
training/eve_perturb.py; bundle built by training/summer_model/train_eve.py.

**This module owns the feature definition and the training table imports it**, the way
shared_build.py imports summer_ml.features. A second copy in the training script is how a live
model and its training table drift apart without anything failing, so there is only one.

The shipped variant is `hrrr`: the day-before 00Z HRRR run and nothing else. The ablation says it
carries essentially all the skill (log loss 0.302 against 0.301 for all 105 inputs) and it is also
the variant with the fewest ways to fail -- no Bluff sensor, no previous-evening station feed, one
forecast download. 00Z of day d is 16:00 PT on d-1, so every input is knowable the evening before.

No eddy red line, unlike the 9am bundle: `KHAF_south` and `46042_nw` are observed at 9am on the day
itself, and the evening before cannot see tomorrow's eddy. An eddy rule built from last evening's
readings would be a new rule with no measurement behind it.
"""
import math
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

NAN = float("nan")
VTS = ("13:00", "14:00", "15:00", "16:00")   # the four valid times the 00Z run is pulled for
MODEL_FILE = os.path.join(os.path.dirname(__file__), "ndf2.joblib")
_M = None

# MSLP gradients and temperature contrasts, as pairs of grid points.
GRADS = (("waddell_off", "sjc", "e_grad_off_sjc"), ("waddell_off", "salinas", "e_grad_off_sal"),
         ("b46012", "modesto", "e_grad_46012_mod"), ("sfo", "sac", "e_grad_sfo_sac"),
         ("b46026", "sjc", "e_grad_46026_sjc"))
TEMPS = (("ridge", "waddell", "e_ridge_minus_beach"), ("sjc", "waddell", "e_sjc_minus_beach"),
         ("sac", "waddell", "e_sac_minus_beach"))


def eve_block(E):
    """{(valid_pt, point): {spd_kt, dir_deg, mslp_mb, t_f}} -> the e_* features.

    Per grid point: the NW component's mean and max and the mean speed across VTS. Then the MSLP
    gradients, the ridge/valley-minus-beach temperature contrasts, how fast the offshore wind builds
    through the afternoon, and the beach-minus-offshore band difference.
    """
    g = lambda vt, pt, key: (E.get((vt, pt)) or {}).get(key)
    f = {}
    with np.errstate(all="ignore"):
        for pt in sorted({k[1] for k in E}):
            nw, sp = [], []
            for vt in VTS:
                s, dd = g(vt, pt, "spd_kt"), g(vt, pt, "dir_deg")
                sp.append(NAN if s is None else s)
                nw.append(s * math.cos(math.radians(dd - 315)) if s is not None and dd is not None else NAN)
            f[f"e_{pt}_nw_mean"] = np.nanmean(nw) if not all(np.isnan(nw)) else NAN
            f[f"e_{pt}_nw_max"] = np.nanmax(nw) if not all(np.isnan(nw)) else NAN
            f[f"e_{pt}_spd_mean"] = np.nanmean(sp) if not all(np.isnan(sp)) else NAN

        def mean_of(pt, key):
            vals = [v for v in (g(vt, pt, key) for vt in VTS) if v is not None]
            return float(np.mean(vals)) if vals else NAN

        for a, b, nm in GRADS:
            f[nm] = mean_of(a, "mslp_mb") - mean_of(b, "mslp_mb")
        for a, b, nm in TEMPS:
            f[nm] = mean_of(a, "t_f") - mean_of(b, "t_f")
        wo = [NAN if (v := g(vt, "waddell_off", "spd_kt")) is None else v for vt in VTS]
        f["e_off_build"] = wo[-1] - wo[0] if not (np.isnan(wo[0]) or np.isnan(wo[-1])) else NAN
        wb = [NAN if (v := g(vt, "waddell", "spd_kt")) is None else v for vt in VTS]
        f["e_band_diff"] = (np.nanmean(wb) - np.nanmean(wo)) \
            if not (all(np.isnan(wb)) or all(np.isnan(wo))) else NAN
    return f


def features(hrrr, d):
    """Live/training features for day d. hrrr: {(kind, valid_pt, point): {...}}; kind == "eve" only."""
    E = {(vt, pt): v for (k, vt, pt), v in (hrrr or {}).items() if k == "eve"}
    f = eve_block(E)
    f["doy"] = d.timetuple().tm_yday
    return f


def _bundle():
    global _M
    if _M is None and os.path.exists(MODEL_FILE):
        import joblib
        _M = joblib.load(MODEL_FILE)
    return _M


def calibrated(p, calib):
    """Displayed chance: the raw chance mapped to how often such evenings really turned good."""
    if not calib:
        return p
    return float(np.interp(p, calib[0], calib[1]))


def predict(feats, variant=None):
    """-> {chance, raw_chance, status, missing, variant} for one variant, or None with no bundle."""
    M = _bundle()
    if not M:
        return None
    import pandas as pd
    name = variant or M.get("default_variant", "hrrr")
    v = M["variants"][name]
    cols = v["columns"]
    missing = [c for c in cols
               if not isinstance(feats.get(c), (int, float)) or np.isnan(feats.get(c, NAN))]
    # Every forecast input comes from one download, so a total miss means the run did not land.
    # Guard on the FORECAST columns, not on `cols`: doy is always present, so a count against the
    # full column list can never reach it. Caught 2026-12-22 by feeding an empty dict -- the model
    # returned a 68% orange built from the day of the year alone, which is precisely the kind of
    # confident answer from no data that a dead feed must never produce.
    forecast_cols = [c for c in cols if c != "doy"]
    if all(c in set(missing) for c in forecast_cols):
        return {"chance": None, "raw_chance": None, "status": None, "missing": missing,
                "variant": name, "reason": "no day-before HRRR run"}
    X = pd.DataFrame([{c: feats.get(c, NAN) for c in cols}])
    p = float(v["model"].predict_proba(X)[0, 1])
    status = "red" if p < v["red_below"] else "green" if p >= v["green_from"] else "orange"
    return {"chance": round(calibrated(p, v.get("calib")) * 100), "raw_chance": round(p * 100, 1),
            "status": status, "missing": missing, "variant": name}


def test_figures(variant=None):
    """The held-out figures recorded in the bundle, for generated accuracy strings."""
    M = _bundle()
    if not M:
        return None
    name = variant or M.get("default_variant", "hrrr")
    return M["variants"][name].get("test")


# ---------------------------------------------------------------- live fetch and daily run
RUN_VERSION = 2
PT = ZoneInfo("America/Los_Angeles")


def fetch_eve(d):
    """The 00Z run for day d, valid 13:00-16:00 PT, all 13 grid points.

    00Z of day d is 16:00 PT on d-1, so this is the forecast available the evening before -- which is
    the whole point, and also the one timing fact worth stating plainly: the run lands at about
    17:00 PT, so NDF-2 has nothing to say before then. Sunset is later than that all season, so the
    evening call is never asked for before the run exists.
    """
    import hrrr_history as HR
    out = {}
    eve = datetime(d.year, d.month, d.day, 0, tzinfo=timezone.utc)
    first = int((datetime(d.year, d.month, d.day, 13, tzinfo=PT).astimezone(timezone.utc)
                 - eve).total_seconds() // 3600)
    for fh in range(first, first + len(VTS)):
        blob = HR.fetch(eve, fh)
        if blob:
            for r in HR.rows_for(HR.decode(blob), d, "eve", eve + timedelta(hours=fh)):
                out[(r["kind"], r["valid_pt"], r["point"])] = r
    return out, f"{eve:%Y-%m-%d %H}Z"


LAND_AFTER = timedelta(minutes=45)      # do not ask for the run before this long after 00Z
PARTIAL_AFTER = timedelta(hours=4)      # by now a run still short of hours is not going to complete


def run(now_pt, target=None, state=None):
    """NDF-2's call for `target` (default tomorrow).

    ONLY A COMPLETE RUN IS CACHED. The tracker runs all day and the forecast lands in the evening, so
    the first run of the day always finds nothing. Until 2026-12-22 that empty answer was cached
    under the date and served until midnight, when the next empty one replaced it: NDF-2 would never
    have made a call. The hours also land one at a time, so a half-landed run is not used until
    PARTIAL_AFTER, and never cached.
    """
    d = target or (now_pt.date() + timedelta(1))
    cache = (state or {}).get("ndf2")
    if cache and cache.get("date") == str(d) and cache.get("v") == RUN_VERSION and cache.get("complete"):
        return cache
    issued = datetime(d.year, d.month, d.day, 0, tzinfo=timezone.utc)
    age = now_pt.astimezone(timezone.utc) - issued
    res = {"date": str(d), "v": RUN_VERSION, "hrrr_run": f"{issued:%Y-%m-%d %H}Z", "complete": False,
           "features_present": 0, "features_total": 0, "model": None}
    if age < LAND_AFTER:
        res["waiting"] = "tonight's forecast run is not out yet"
        return res
    hrrr, _ = fetch_eve(d)
    hours = {vt for (_, vt, _), r in hrrr.items() if r.get("spd_kt") is not None}
    res["complete"] = set(VTS) <= hours
    if not res["complete"] and age < PARTIAL_AFTER:
        res["waiting"] = f"{len(hours)} of {len(VTS)} forecast hours are out"
        return res
    feats = features(hrrr, d)
    res["features_present"] = sum(1 for v in feats.values() if isinstance(v, (int, float)) and not np.isnan(v))
    res["features_total"] = len(feats)
    res["model"] = predict(feats)
    if state is not None and res["complete"]:
        state["ndf2"] = res
    return res
