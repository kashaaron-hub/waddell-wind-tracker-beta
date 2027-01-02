"""Several models, used only where each one helps (user, 2026-12-22: "use the best combinations ... without compromise").

SUMMER 9AM  The main model's call stands. A second opinion (forest, linear, the 5am forecast alone, last
            night's forecast alone) can do two things: turn an undecided day green past a line set on past
            undecided days (never red: there it was right 12 of 16 times), and make a day undecided when it
            calls the exact opposite. It never turns an eddy morning green. This changes about 1 day in 120.
EVENING     April to September, six models averaged make the call and the percentage: five on the HRRR run plus the Week
            tab's model for the same day (owner's approval 2027-01-02). Without the Week run, NDF-2's pair makes the
            call, as it did until then, and the five make the percentage.
EARLY       A better single model, and an averaged percentage.
WINTER      Four models averaged, on last evening's forecast run, plus the 9am run once it lands.

Tests: training/hybrid.py, hybrid_calls.py, hybrid_check.py, winter.py. Bundle: training/train_hybrid.py.
Any missing piece falls back to the call that would have been made without this module.
"""
import math
import os

import numpy as np

from . import ndf2

FILE = os.path.join(os.path.dirname(__file__), "hybrid.joblib")
TREND = ("me_waddell_off_nw_mean", "me_waddell_nw_mean", "me_b46012_nw_mean", "me_grad_off_sjc", "me_grad_sfo_sac",
         "me_sac_minus_beach", "mx_pbl_off", "mx_vi_off")
_M = None


def bundle():
    global _M
    if _M is None and os.path.exists(FILE):
        import joblib
        _M = joblib.load(FILE)
    return _M or {}


def _f(v):
    return np.nan if v is None else float(v)


def run_row(prefix, feats):
    """An evening-style feature dict (e_*, ex_*) under the names the hybrid was trained with."""
    out = {}
    for k, v in (feats or {}).items():
        if k.startswith("e_"):
            out[f"{prefix}me_{k[2:]}"] = _f(v)
        elif k.startswith("ex_"):
            out[f"{prefix}mx_{k[3:]}"] = _f(v)
    return out


def trend(row):
    """How the forecast moved from last night to this morning, and how far apart the three runs are."""
    out = {}
    for k in TREND:
        v = [row.get(p + k, np.nan) for p in ("", "a5_", "ev_")]
        out["tr_" + k], out["sp_" + k] = v[0] - v[2], max(v) - min(v) if not any(math.isnan(x) for x in v) else np.nan
    return out


def tidy(X):
    """Same rounding in training and live. Without it trees split between values that differ only in the last
    digit of a float, and a stored-and-reread input moved the winter chance by up to 8 points (2026-12-22)."""
    return np.round(X, 3)


def _avg(members, row, more=()):
    """Average on the log-odds scale; `more`: chances made elsewhere that count as one member each."""
    z = [math.log(p / (1 - p)) for p in (min(max(float(x), .005), .995) for x in more)]
    for m in members:
        p = float(m["model"].predict_proba(tidy(np.array([[row.get(c, np.nan) for c in m["columns"]]], float)))[0, 1])
        p = min(max(p, .005), .995)
        z.append(math.log(p / (1 - p)))
    return 1 / (1 + math.exp(-sum(z) / len(z)))


def _chance(block, row, status, fallback, week=None):
    """The averaged percentage, unless it would argue with the call; then the main model's own."""
    six = week is not None and "calib_week" in block
    c = round(float(np.interp(_avg(block["chance"], row, [week] if six else []), *block["calib_week" if six else "calib"])) * 100)
    return fallback if fallback is not None and ((status == "green" and c < 60) or (status == "red" and c > 40)) else c


def _has(feats, key="e_waddell_off_nw_mean"):
    v = (feats or {}).get(key)
    return isinstance(v, (int, float)) and v == v


def nine(main, feats9, early, last):
    """The hybrid 9am call from the main model's result, or a copy of it when a forecast run is missing."""
    B = bundle().get("nine")
    out = {**main, "second": None}
    if not B or main.get("stand_in") or not _has(early) or not _has(last):
        return out
    row = {k: _f(v) for k, v in feats9.items()}
    row.update(run_row("a5_", early)); row.update(run_row("ev_", last)); row.update(trend(row))
    p = _avg(B["second"], row)
    says = "red" if p < B["own"][0] else "green" if p >= B["own"][1] else "orange"
    status = main["status"]
    if status == "orange":
        if p >= B["hard"][1] and not main.get("eddy"):
            status = "green"
    elif {status, says} == {"red", "green"}:
        status = "orange"
    return {**out, "status": status, "main_status": main["status"], "chance": _chance(B, row, status, main["chance"]), "avg": round(_avg(B["chance"], row), 4),
            "second": {"says": says, "raw": round(p * 100, 1)}}


def refine(kind, pred, feats, last=None, week=None):
    """Better percentage (and for the early call, a better model) for ndf2's evening and early results.
    week: the Week tab's chance for the same day (evening only). It reads GEFS, GFS and ECMWF where the other five read HRRR, and as
    a sixth equal member it improved the held-out chance in 6 of 6 seasons (training/global_final.py). Since 2027-01-02 the six also make the
    call, on lines at 5% missed / 95% right: 40 wrong calls against the pair's 45 on the same days. The pair's own call is kept in "pair"."""
    B = bundle().get(kind)
    if not B or not pred or not pred.get("status") or not _has(feats) or any(
            isinstance(v, float) and v != v for k, v in feats.items() if k.startswith("ex_")):
        return pred
    row = {"doy": _f(feats["doy"]), **run_row("ev_" if kind == "evening" else "a5_", feats)}
    if kind == "early":
        m = B["main"]
        p = _avg([m], row)
        pred = {**pred, "raw_chance": round(p * 100, 1), "variant": "early+", "status": "red" if p < m["red"] else "green" if p >= m["green"] else "orange",
                "chance": round(float(np.interp(p, *m["calib"])) * 100)}
        if not _has(last):
            return pred
        row.update(run_row("ev_", last))
    week = week if kind == "evening" else None
    if week is not None and (six := B.get("six")):
        p = _avg(B["chance"], row, [week])
        pred = {**pred, "pair": [pred["chance"], pred["status"]], "variant": "six", "raw_chance": round(p * 100, 1),
                "status": "red" if p < six["red"] else "green" if p >= six["green"] else "orange"}
    return {**pred, "chance": _chance(B, row, pred["status"], pred["chance"], week), "avg": round(_avg(B["chance"], row), 4),
            **({"week": round(week, 4), "avg_week": round(_avg(B["chance"], row, [week]), 4)} if week is not None else {})}


# ---------------------------------------------------------------- winter
def winter_block(E, prefix):
    """NDF-2's block plus what a winter day needs: cross-shore wind and the pressure rise behind a front."""
    f = ndf2.eve_block(E)
    g = lambda vt, p, k: (E.get((vt, p)) or {}).get(k)
    VT = ndf2.VTS
    for p in ("waddell", "waddell_off", "b46012", "b46026"):
        v = [g(vt, p, "spd_kt") * math.sin(math.radians(g(vt, p, "dir_deg") - 315)) for vt in VT
             if g(vt, p, "spd_kt") is not None and g(vt, p, "dir_deg") is not None]
        f[f"e_{p}_x_mean"] = float(np.mean(v)) if v else np.nan
    for p in ("waddell_off", "sfo", "sac"):
        a, b = g(VT[0], p, "mslp_mb"), g(VT[-1], p, "mslp_mb")
        f[f"e_{p}_dp"] = b - a if a is not None and b is not None else np.nan
    return {prefix + k: v for k, v in f.items()}


def winter(d, eve, run9=None):
    """{status, chance, kind} for day d. eve / run9: winter_block() of the evening and 9am runs."""
    B = bundle()
    if not B.get("winter_eve") or not eve:
        return None
    both = bool(run9)
    row = {"doy": float(d.timetuple().tm_yday), **eve, **(run9 or {})}
    m = B["winter_day" if both else "winter_eve"]
    p = _avg(m["members"], row)
    return {"status": "red" if p < m["red"] else "green" if p >= m["green"] else "orange", "raw": round(p * 100, 1),
            "chance": round(float(np.interp(p, *m["calib"])) * 100), "kind": "day" if both else "evening"}


def winter_record(kind):
    t = (bundle().get("winter_day" if kind == "day" else "winter_eve") or {}).get("test")
    if not t:
        return None
    return (f"5 winters (Nov–Feb): {round(t['greens'] * t['green_right'])} of {t['greens']} greens right · missed {t['missed']} of {t['good']} good days · "
            f"yellow on {t['yellow'] * 100:.0f}% of days.")
