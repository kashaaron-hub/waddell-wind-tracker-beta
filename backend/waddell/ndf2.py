"""WWF-NDF-2: the trained evening next-day model.

Approved by the user 2026-12-22 to replace WWF-NDF-1's hand-set formula as the evening call, with
NDF-1 kept logging alongside. Scored in claude/evening-model-2026-12-22.md; perturbation test in
training/eve_perturb.py; bundle built by training/summer_model/train_eve.py.

**This module owns the feature definition and the training table imports it**, the way
shared_build.py imports summer_ml.features. A second copy in the training script is how a live
model and its training table drift apart without anything failing, so there is only one.

The shipped variant is `blend` (2026-12-22): the average of `hrrr` and the same model with forecast
visibility. `hrrr` is the day-before 00Z HRRR run and nothing else, and answers alone if visibility
is missing; it also keeps logging as the challenger. The ablation says it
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


# Marine-layer depth, sunlight and visibility from the same forecast (2026-12-22), averaged over the
# afternoon hours and the points named. One definition for the 9am model, NDF-2 and training.
EXTRA_FIELDS = ["HPBL:surface", "DSWRF:surface", "VIS:surface"]
EXTRA = {"pbl_off": ("pbl_ft", ("waddell_off",)), "pbl_coast": ("pbl_ft", ("waddell", "hmb")),
         "pbl_inland": ("pbl_ft", ("sjc", "salinas")), "so_coast": ("solar_wm2", ("waddell", "hmb")),
         "so_inland": ("solar_wm2", ("sac", "modesto", "sjc")),
         "vi_off": ("vis_mi", ("waddell_off", "b46012")), "vi_coast": ("vis_mi", ("waddell", "hmb"))}


# Columns that stop being trustworthy when the `waddell` gridpoint alone drops out of the morning
# run. Measured 2026-12-23 (training/partial_outage.py and the run doc): fed blanks for these the
# full model's greens-right falls 94.7% -> 84.5% and it calls 79 bad days green instead of 23 --
# silently, because the other 12 points are still there and nothing in the row looks wrong.
# One definition, shared by summer_ml.hrrr_fallback (detection) and train_shadow (the stand-in).
BEACH_COLS = ("me_waddell_nw_mean", "me_waddell_nw_max", "me_waddell_spd_mean",
              "me_ridge_minus_beach", "me_sjc_minus_beach", "me_sac_minus_beach",
              "me_band_diff", "mx_pbl_coast", "mx_so_coast", "mx_vi_coast")


def extra_block(E):
    f = {}
    for nm, (key, pts) in EXTRA.items():
        v = [x for vt in VTS for p in pts if (x := (E.get((vt, p)) or {}).get(key)) is not None and x == x]
        f[nm] = float(np.mean(v)) if v else NAN
    return f


def features(hrrr, d):
    """Live/training features for day d. hrrr: {(kind, valid_pt, point): {...}}; kind == "eve" only."""
    E = {(vt, pt): v for (k, vt, pt), v in (hrrr or {}).items() if k == "eve"}
    f = eve_block(E)
    f.update({"ex_" + k: v for k, v in extra_block(E).items()})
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
    """-> {chance, raw_chance, status, missing, variant} for one variant, or None with no bundle.

    A blend averages the chances of its members. If the input that sets a member apart did not arrive,
    the plain model answers alone, on its own cutoffs."""
    M = _bundle()
    if not M:
        return None
    import pandas as pd
    gone = lambda c: not isinstance(feats.get(c), (int, float)) or np.isnan(feats.get(c, NAN))
    name = variant or M.get("default_variant", "hrrr")
    v = M["variants"][name]
    if v.get("members") and any(gone(c) for m in v["members"] for c in M["variants"][m]["columns"] if c.startswith("ex_")):
        name = v["members"][0]
        v = M["variants"][name]
    members = [M["variants"][m] for m in v["members"]] if v.get("members") else [v]
    cols = sorted({c for m in members for c in m["columns"]})
    missing = [c for c in cols if gone(c)]
    # Guard on the FORECAST columns, not on `cols`: doy is always present, so a count against the full
    # list can never reach it. Caught 2026-12-22: an empty dict returned a 68% orange from the date alone.
    if set(cols) - {"doy"} <= set(missing):
        return {"chance": None, "raw_chance": None, "status": None, "missing": missing,
                "variant": name, "reason": "no day-before HRRR run"}
    p = float(np.mean([m["model"].predict_proba(pd.DataFrame([{c: feats.get(c, NAN) for c in m["columns"]}]))[0, 1]
                       for m in members]))
    status = "red" if p < v["red_below"] else "green" if p >= v["green_from"] else "orange"
    return {"chance": round(calibrated(p, v.get("calib")) * 100), "raw_chance": round(p * 100, 1),
            "status": status, "missing": missing, "variant": name}


def test_figures(variant=None):
    """The held-out figures recorded in the bundle, for generated accuracy strings."""
    if variant == "six":
        from . import hybrid
        return ((hybrid.bundle().get("evening") or {}).get("six") or {}).get("test")
    M = _bundle()
    if not M:
        return None
    name = variant or M.get("default_variant", "hrrr")
    return M["variants"][name].get("test")


# ---------------------------------------------------------------- live fetch and daily run
RUN_VERSION = 5
PT = ZoneInfo("America/Los_Angeles")


def fetch_run(d, issued):
    """The HRRR run `issued` (UTC), valid 13:00-16:00 PT on day d, all 13 grid points. Rows are tagged "eve"
    whichever run it is, because features() reads that kind."""
    import hrrr_history as HR
    out = {}
    first = int((datetime(d.year, d.month, d.day, 13, tzinfo=PT).astimezone(timezone.utc)
                 - issued).total_seconds() // 3600)
    for fh in range(first, first + len(VTS)):
        blob = HR.fetch(issued, fh, extra=EXTRA_FIELDS)
        if blob:
            for r in HR.rows_for(HR.decode(blob), d, "eve", issued + timedelta(hours=fh)):
                out[(r["kind"], r["valid_pt"], r["point"])] = r
    return out


LAND_AFTER = timedelta(minutes=45)      # do not ask for a run before this long after it is issued
PARTIAL_AFTER = timedelta(hours=4)      # by now a run still short of hours is not going to complete


def _call(now_pt, d, issued, variant, key, state, also=()):
    """One model call from one forecast run.

    ONLY A COMPLETE RUN IS CACHED. The tracker runs all day and a forecast lands at one moment in it, so
    the first run of the day always finds nothing. Until 2026-12-22 that empty answer was cached under
    the date and served until midnight, when the next empty one replaced it: NDF-2 would never have made
    a call. The hours also land one at a time, so a half-landed run is not used until PARTIAL_AFTER.
    """
    cache = (state or {}).get(key)
    if cache and cache.get("date") == str(d) and cache.get("v") == RUN_VERSION and cache.get("complete"):
        return cache
    age = now_pt.astimezone(timezone.utc) - issued
    res = {"date": str(d), "v": RUN_VERSION, "hrrr_run": f"{issued:%Y-%m-%d %H}Z", "complete": False,
           "features_present": 0, "features_total": 0, "model": None}
    if age < LAND_AFTER:
        res["waiting"] = "the forecast run is not out yet"
        return res
    hrrr = fetch_run(d, issued)
    hours = {vt for (_, vt, _), r in hrrr.items() if r.get("spd_kt") is not None}
    res["complete"] = set(VTS) <= hours
    if not res["complete"] and age < PARTIAL_AFTER:
        res["waiting"] = f"{len(hours)} of {len(VTS)} forecast hours are out"
        return res
    feats = features(hrrr, d)
    res["features_present"] = sum(1 for v in feats.values() if isinstance(v, (int, float)) and not np.isnan(v))
    res["features_total"] = len(feats)
    res["model"] = predict(feats, variant)
    clean = lambda f: {k: (None if v is None or v != v else float(v)) for k, v in f.items()}
    res["features"] = clean(feats)                         # the 9am hybrid reads these
    from . import config as C, hybrid
    try:                                                   # a better percentage, and a better early model
        last = (state or {}).get("last_night") or {}
        last = last.get("features") if last.get("date") == str(d) else None
        from . import week
        res["model"] = hybrid.refine("early" if variant == "early" else "evening", res["model"], feats, last,
                                     None if variant == "early" else week.day_one(d))
        if C.season(d.month, d.day) == "winter":
            res["winter"] = clean(hybrid.winter_block({(vt, p): r for (_, vt, p), r in hrrr.items()}, "w0_"))
    except Exception as e:
        print(f"Hybrid refine failed ({key}): {type(e).__name__}: {e}")
    res["challengers"] = {k: [c.get("chance"), c.get("status")] for k in also if (c := predict(feats, k))}
    if (res["model"] or {}).get("pair"):                   # the call the two-model NDF-2 would have made, kept in the log
        res["challengers"]["blend"] = res["model"]["pair"]
    if state is not None and res["complete"]:
        state[key] = res
    return res


def run(now_pt, target=None, state=None):
    """NDF-2's call for `target` (default tomorrow), from the 00Z run (16:00-17:00 PT the evening before)."""
    d = target or (now_pt.date() + timedelta(1))
    return _call(now_pt, d, datetime(d.year, d.month, d.day, 0, tzinfo=timezone.utc), None, "ndf2", state, also=("hrrr",))


def run_early(now_pt, state=None):
    """Today's call from the 5am run, before any 9am reading exists. Leads the page until the 9:15 call
    (user, 2026-12-22). Held out it decides 90% of days with 94.5% of greens right (hybrid.py, 2026-12-22)."""
    d = now_pt.date()
    issued = datetime(d.year, d.month, d.day, 9, tzinfo=PT).astimezone(timezone.utc) - timedelta(hours=4)
    return _call(now_pt, d, issued, "early", "early", state)


def run_last_night(now_pt, state=None):
    """Last evening's NDF-2 call, now about TODAY: covers midnight until the 5am run lands (about 6:30)."""
    d = now_pt.date()
    return _call(now_pt, d, datetime(d.year, d.month, d.day, 0, tzinfo=timezone.utc), None, "last_night", state)


def before_nine(now_pt, state=None):
    """(source, result) for today's call before 9:15: the early call, else last night's, else (None, early)."""
    if (now_pt.hour, now_pt.minute) < (12, 30):       # first: the early call's percentage reads it (hybrid.py)
        run_last_night(now_pt, state=state)
    early = run_early(now_pt, state=state)
    called = (early.get("model") or {}).get("status")
    if (now_pt.hour, now_pt.minute) >= (12, 30):      # nothing reads it after midday; do not keep fetching
        return ("early", early) if called else (None, early)
    last = run_last_night(now_pt, state=state)
    if called:                                        # its job is to confirm last night's call, so carry that along
        lm = last.get("model") or {}
        return "early", {**early, "last_night": {k: lm.get(k) for k in ("status", "chance")} if lm.get("status") else None}
    return ("last_night", last) if (last.get("model") or {}).get("status") else (None, early)


def run_nine_winter(now_pt, state=None):
    """winter_block of today's 9am run (out by about 10:15), or None until it is complete."""
    from . import hybrid
    d = now_pt.date()
    c = (state or {}).get("winter9")
    if c and c.get("date") == str(d):
        return c["block"]
    issued = datetime(d.year, d.month, d.day, 9, tzinfo=PT).astimezone(timezone.utc)
    if now_pt.hour >= 16 or now_pt.astimezone(timezone.utc) - issued < LAND_AFTER:
        return None
    h = fetch_run(d, issued)
    if any((h.get(("eve", vt, p)) or {}).get("spd_kt") is None for vt in VTS for p in ("waddell", "waddell_off")):
        return None
    b = {k: (None if v != v else float(v)) for k, v in hybrid.winter_block({(vt, p): r for (_, vt, p), r in h.items()}, "w9_").items()}
    if state is not None:
        state["winter9"] = {"date": str(d), "block": b}
    return b


def record(variant):
    """Held-out track record in one sentence, in the same words as accuracy.line()."""
    f = (((_bundle() or {}).get("variants") or {}).get(variant) or {}).get("test")
    if variant == "early+":
        from . import hybrid
        f = (hybrid.bundle().get("early") or {}).get("test")
    if variant == "six":
        f = test_figures("six")
    if not f:
        return None
    return (f"6 seasons, all days: {f['green_right'] * 100:.0f}% of greens were right · misses "
            f"{f['red_miss'] * 100:.0f}% of good days · decides {f['decided'] * 100:.0f}% of days.")
