"""Trained summer model, running in the background (shadow): chance that today turns into a session, as of 9am.

Not shown in the app yet. It runs next to the live rules so the two can be compared on real days before it takes over
(scoreboard rule: the new model has to beat the old one).

Inputs (all free): NWS airport observations, NDBC buoys, NOAA HRRR on AWS (the run published by the 9am call, i.e. the
7am run), GOES-West clear-sky mask (fog boxes + 0.1° grid at 7, 8, 9am), NOAA CO-OPS water temperature and wind,
the Oakland balloon marine layer. Features are computed exactly as in training/summer_model/feat.py + feat2.py,
as of 9:00 PT, so the 9am call can be made by any run later that day.

All data go through one normalised structure (see `features`), so training data can be run through the same code
(tests/test_summer_ml.py checks parity with the training table).
"""
import bisect
import math
import os
from datetime import datetime, date, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from . import ndf2

PT = ZoneInfo("America/Los_Angeles")
ASOS = ("KHAF", "KMRY", "KWVI", "KSFO", "KOAK", "KSQL", "KSAC", "KLVK", "KSJC", "KSNS", "KMOD", "KACV", "KRBL")
WIND_ST = ("KHAF", "KMRY", "KWVI", "KSFO", "KOAK", "KSQL")
BUOYS = ("46012", "46042", "46026")
HRRR_POINTS = ("b46012", "b46042", "b46026", "waddell_off", "anonuevo_off", "waddell", "hmb")
COOPS_WT = (("9413450", "wt_mry"), ("9414290", "wt_sf"), ("9413745", "wt_sc"))
# 9am dewpoint is carried through the ASOS tuple (index 5) but is NOT a model feature: every variant failed the
# scoreboard on the lag2 table, 2026-12-13 (see claude/model-scoreboard.md). Kept so a future test is a one-liner.
DWP_VALLEY = ("KSAC", "KMOD", "KLVK", "KSJC", "KSNS")
DWP_COAST = ("KHAF", "KSFO", "KMRY")
GLAT = [round(36.80 + 0.1 * i, 2) for i in range(8)]
GLON = [round(-122.90 + 0.1 * j, 2) for j in range(10)]
HOUR = 9
LAG_H = 2                      # HRRR run used at the 9am call: 7am (the 9am run is published around 10:30)
MODEL_FILE = os.path.join(os.path.dirname(__file__), "summer_ml.joblib")
NAN = float("nan")


def _at(row, i):
    """row[i], or None when the row is shorter than i+1.

    Feeds do not all carry every field -- a source that supplies no dewpoint yields a shorter
    tuple -- and before 2026-12-19 asking for a missing field raised IndexError inside feature
    building, which would have taken out the whole call.
    """
    return row[i] if len(row) > i else None


# ---------------------------------------------------------------- series helper (same semantics as training)
class Series:
    """rows: tuples (t_utc, v1, v2, ...). get(t, i, maxage): newest row at or before t, no older than maxage
    minutes, whose column i is not None → (value, row)."""

    def __init__(self, rows):
        rows = sorted((r for r in rows if r and r[0] is not None), key=lambda r: r[0])
        self.t = [r[0] for r in rows]
        self.r = rows

    def get(self, t, i, maxage=75):
        j = bisect.bisect_right(self.t, t) - 1
        while j >= 0 and (t - self.t[j]).total_seconds() <= maxage * 60:
            v = _at(self.r[j], i)          # a short row means that field is missing, not an error
            if v is not None:
                return v, self.r[j]
            j -= 1
        return None, None

    def maxin(self, t0, t1, i):
        a = bisect.bisect_left(self.t, t0)
        b = bisect.bisect_right(self.t, t1)
        vals = [v for k in range(a, b) if (v := _at(self.r[k], i)) is not None]
        return max(vals) if vals else None


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _nw(spd, d, ang=315):
    return None if spd is None or d is None else spd * math.cos(math.radians(d - ang))


def _nan(v):
    return NAN if v is None else v


def gridstats(r):
    if not r or not r.get("grid"):
        return None
    c = [_num(x) for x in r["grid"].split(";")]
    if len(c) != 80:
        return None
    a = np.array([np.nan if v is None else v for v in c]).reshape(8, 10)
    tot = np.nanmean(a)
    lons = np.array(GLON) + 0.05
    lats = np.array(GLAT) + 0.05
    w = np.nan_to_num(a)
    ce = (w.sum(0) * lons).sum() / w.sum() if w.sum() > 0 else np.nan
    cn = (w.sum(1) * lats).sum() / w.sum() if w.sum() > 0 else np.nan
    near = np.nanmean(a[2:4, 4:7])
    far = np.nanmean(a[:, :3])
    return tot, ce, cn, near, far


# ---------------------------------------------------------------- features
def features(inp, d, hour=HOUR):
    """inp (normalised inputs for day d):
        asos:   {station: [(t_utc, speed_kt, dir_deg, mslp_mb, temp_f, dewpoint_f), ...]}
        buoys:  {buoy: [(t_utc, speed_kt, dir_deg), ...]}
        fog:    {"07:00"|"08:00"|"09:00"|...: {coast, offshore, mbay, hills, grid}}
        hrrr:   {(kind, "HH:MM", point): {spd_kt, dir_deg, mslp_mb, t_f}}   kinds anl9 / run9 / eve
        coops:  {"9413450"|"9414290"|"9413745": [(t_utc, water_f)], "fp": [(t_utc, speed_kt, dir_deg)]}
        balloon: {marine_layer_ft}
    Returns {feature: value} with NaN for anything missing."""
    S_ = lambda v: v if isinstance(v, Series) else Series(v or [])
    A = {st: S_(inp.get("asos", {}).get(st)) for st in ASOS}
    B = {b: S_(inp.get("buoys", {}).get(b)) for b in BUOYS}
    F = inp.get("fog", {}) or {}
    Hh = inp.get("hrrr", {}) or {}
    t = datetime(d.year, d.month, d.day, hour, 0, tzinfo=PT).astimezone(timezone.utc)
    t3 = t - timedelta(hours=3)
    f = {"doy": d.timetuple().tm_yday}
    for st in WIND_ST:
        s, row = A[st].get(t, 1, 60)
        dd = row[2] if row else None
        f[st + "_spd"] = _nan(s)
        f[st + "_nw"] = _nw(s, dd) if s is not None and dd is not None else NAN
        f[st + "_south"] = float(s is not None and dd is not None and 130 <= dd <= 220 and s >= 5) if s is not None else NAN
    for b in BUOYS:
        s, row = B[b].get(t, 1, 90)
        dd = row[2] if row else None
        f[b + "_spd"] = _nan(s)
        f[b + "_nw"] = _nw(s, dd) if s is not None and dd is not None else NAN

    def P(st, tt=t):
        return A[st].get(tt, 3, 90)[0]

    def Tm(st):
        return A[st].get(t, 4, 90)[0]

    p_sfo, p_sac, p_mry = P("KSFO"), P("KSAC"), P("KMRY")
    q_sfo, q_sac = P("KSFO", t3), P("KSAC", t3)
    f["grad"] = p_sfo - p_sac if p_sfo and p_sac else NAN
    f["grad_trend"] = f["grad"] - (q_sfo - q_sac) if p_sfo and p_sac and q_sfo and q_sac else NAN
    f["grad_mry"] = p_mry - p_sac if p_mry and p_sac else NAN
    ts, tf = Tm("KSAC"), Tm("KSFO")
    f["sac_t"] = ts if ts else NAN
    f["sac_sfo_dt"] = ts - tf if ts and tf else NAN
    yd = datetime(d.year, d.month, d.day, tzinfo=PT) - timedelta(1)
    mx = A["KSAC"].maxin((yd + timedelta(hours=12)).astimezone(timezone.utc), (yd + timedelta(hours=19)).astimezone(timezone.utc), 4)
    f["sac_tmax_yday"] = mx if mx else NAN
    r8 = F.get("08:00")
    for reg in ("coast", "offshore", "mbay", "hills"):
        f[f"fog_{reg}_08"] = _nan(_num(r8[reg])) if r8 else NAN

    for a, b, nm in (("KACV", "KMRY", "grad_acv_mry"), ("KRBL", "KSFO", "grad_rbl_sfo"), ("KSFO", "KSJC", "grad_sfo_sjc"),
                     ("KSFO", "KMOD", "grad_sfo_mod"), ("KMRY", "KSNS", "grad_mry_sns")):
        pa, pb = P(a), P(b)
        f[nm] = pa - pb if pa and pb else NAN
    for st in ("KLVK", "KSJC", "KMOD", "KSNS"):
        v = Tm(st)
        f[st + "_t"] = v if v else NAN
    th = Tm("KHAF")
    f["lvk_haf_dt"] = f["KLVK_t"] - th if th and not np.isnan(f["KLVK_t"]) else NAN
    # 9am valley dewpoint: the mean of whichever of the five inland stations reported, exactly as
    # training/summer_model/dewpoint_features.py builds it (nanmean, so a missing station is dropped
    # rather than blanking the feature). Shipped 2026-12-19; the gain is better-calibrated chances,
    # and it needs most of the five, so dwp_n is carried for the dropout monitor.
    dws = [v for v in (A[st].get(t, 5, 90)[0] for st in DWP_VALLEY) if v is not None]
    f["dwp_valley"] = float(np.mean(dws)) if dws else NAN
    f["dwp_n"] = float(len(dws))


    def h(kind, vt, pt, key):
        v = (Hh.get((kind, vt, pt)) or {}).get(key)
        return NAN if v is None else v

    for pt in HRRR_POINTS:
        s, dd = h("anl9", "09:00", pt, "spd_kt"), h("anl9", "09:00", pt, "dir_deg")
        f["h_" + pt + "_nw"] = s * math.cos(math.radians(dd - 315)) if not np.isnan(s) and not np.isnan(dd) else NAN
        f["h_" + pt + "_spd"] = s
    m = lambda pt: h("anl9", "09:00", pt, "mslp_mb")
    f["h_grad_off_sjc"] = m("waddell_off") - m("sjc")
    f["h_grad_off_sal"] = m("waddell_off") - m("salinas")
    f["h_grad_46012_mod"] = m("b46012") - m("modesto")
    f["h_grad_sfo_sac"] = m("sfo") - m("sac")
    f["h_ridge_minus_beach"] = h("anl9", "09:00", "ridge", "t_f") - h("anl9", "09:00", "waddell", "t_f")
    vts = ("13:00", "14:00", "15:00", "16:00")
    with np.errstate(all="ignore"):
        fc = [h("run9", vt, "waddell_off", "spd_kt") * math.cos(math.radians(h("run9", vt, "waddell_off", "dir_deg") - 315)) for vt in vts]
        f["h_fc_nw_mean"] = np.nanmean(fc) if not all(np.isnan(fc)) else NAN
        f["h_fc_nw_max"] = np.nanmax(fc) if not all(np.isnan(fc)) else NAN
        fe = [h("eve", vt, "waddell_off", "spd_kt") * math.cos(math.radians(h("eve", vt, "waddell_off", "dir_deg") - 315)) for vt in vts]
        f["h_eve_nw_mean"] = np.nanmean(fe) if not all(np.isnan(fe)) else NAN
        # band closeness (user's observation, 2026-12-01): beach wind vs offshore wind in the 1–4pm forecast
        wb = [h("run9", vt, "waddell", "spd_kt") for vt in vts]
        wo = [h("run9", vt, "b46012", "spd_kt") for vt in vts]
        beach = np.nanmean(wb) if not all(np.isnan(wb)) else NAN
        off = np.nanmean(wo) if not all(np.isnan(wo)) else NAN
    # The same afternoon forecast at all 13 grid points (2026-12-22). Until then this model read it at
    # one point and NDF-2 read it at thirteen. Same builder as NDF-2, fed the morning run.
    R9 = {(vt, pt): v for (k, vt, pt), v in Hh.items() if k == "run9"}
    f.update({"m" + k: v for k, v in ndf2.eve_block(R9).items()})
    f.update({"mx_" + k: v for k, v in ndf2.extra_block(R9).items()})      # depth, sunlight, visibility
    f["band_ratio"] = beach / max(off, 1) if not np.isnan(beach) and not np.isnan(off) else NAN
    f["band_diff"] = beach - off

    H0, H2 = f"{hour:02d}:00", f"{max(hour - 2, 6):02d}:00"      # names say 07/09 (the 9am call); they mean call-2h / call
    g7 = gridstats(F.get(H2))
    g9 = gridstats(F.get(H0) or F.get(f"{min(hour, 13):02d}:30"))
    for nm, g in (("g9", g9), ("g7", g7)):
        for i, lab in enumerate(("tot", "lon", "lat", "near", "far")):
            f[f"{nm}_{lab}"] = g[i] if g else NAN
    if g7 and g9:
        f["fog_move_east"] = g9[1] - g7[1]; f["fog_move_north"] = g9[2] - g7[2]
        f["fog_tot_change"] = g9[0] - g7[0]; f["fog_near_change"] = g9[3] - g7[3]
    else:
        f["fog_move_east"] = f["fog_move_north"] = f["fog_tot_change"] = f["fog_near_change"] = NAN
    r9 = F.get(H0) or F.get(f"{hour - 1:02d}:30")
    r7 = F.get(H2)
    for reg in ("coast", "offshore", "mbay", "hills"):
        f[f"fog_{reg}_09"] = _nan(_num(r9[reg])) if r9 else NAN
        f[f"fog_{reg}_07"] = _nan(_num(r7[reg])) if r7 else NAN
    f["fog_clearing"] = f["fog_coast_07"] - f["fog_coast_09"]

    C = inp.get("coops", {}) or {}
    for st, nm in COOPS_WT:
        v, _ = S_(C.get(st)).get(t, 1, 180)
        f[nm] = v if v else NAN
    v, row = S_(C.get("fp")).get(t, 1, 60)
    f["fp_nw"] = v * math.cos(math.radians(row[2] - 315)) if v is not None and row and row[2] is not None else NAN
    f["marine_layer_ft"] = _num((inp.get("balloon") or {}).get("marine_layer_ft")) or NAN
    return f


# ---------------------------------------------------------------- live fetch → normalised inputs
def _ts(s):
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except Exception:
        return None


def _hrrr(d, now_utc, lag=LAG_H):
    """HRRR values for day d from the run `lag` hours before 9am (2 = the 7am run, what's out at the 9am call; 0 = the
    9am run, out by ~10:30, used from the midday call on; earlier runs if missing) and the 00Z run (evening before).
    Returns {(kind, 'HH:MM', point): {...}} and the run used."""
    import hrrr_history as HR
    out, used = {}, None
    nine = datetime(d.year, d.month, d.day, HOUR, tzinfo=PT).astimezone(timezone.utc)
    for lg in (lag, lag + 1, lag + 2):
        run = nine - timedelta(hours=lg)
        rows = []
        for kind, fh in [("anl9", lg)] + [("run9", x + lg) for x in (4, 5, 6, 7)]:
            blob = HR.fetch(run, fh, extra=ndf2.EXTRA_FIELDS if kind == "run9" and lag == LAG_H else False)
            if not blob:
                rows = None
                break
            rows += HR.rows_for(HR.decode(blob), d, kind, run + timedelta(hours=fh))
        if rows:
            used = f"{run:%Y-%m-%d %H}Z"
            for r in rows:
                out[(r["kind"], r["valid_pt"], r["point"])] = r
            break
    eve = datetime(d.year, d.month, d.day, 0, tzinfo=timezone.utc)
    first = int((datetime(d.year, d.month, d.day, 13, tzinfo=PT).astimezone(timezone.utc) - eve).total_seconds() // 3600)
    for fh in range(first, first + 4):
        blob = HR.fetch(eve, fh)
        if blob:
            for r in HR.rows_for(HR.decode(blob), d, "eve", eve + timedelta(hours=fh)):
                out[(r["kind"], r["valid_pt"], r["point"])] = r
    return out, used


def _coops_latest(station, product, d):
    import requests
    from . import config as Cf
    try:
        r = requests.get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter",
                         params={"product": product, "station": station, "begin_date": f"{d - timedelta(1):%Y%m%d}",
                                 "end_date": f"{d:%Y%m%d}", "time_zone": "gmt", "units": "english", "format": "json",
                                 "application": "waddell"}, headers={"User-Agent": Cf.USER_AGENT}, timeout=30)
        r.raise_for_status()
        out = []
        for x in r.json().get("data", []):
            t = datetime.strptime(x["t"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            if product == "wind":
                out.append((t, _num(x.get("s")), _num(x.get("d"))))
            else:
                out.append((t, _num(x.get("v"))))
        return out
    except Exception as e:
        print(f"CO-OPS {station} {product} failed: {type(e).__name__}")
        return []


def fetch_inputs(d, now_utc, balloon=None, hour=HOUR, lag=LAG_H):
    """Live inputs for day d as of `hour` (call any time after hour:15 PT). balloon: the engine's parsed sounding."""
    from . import sources as S
    from . import fog as FG
    asos = {}
    for st in ASOS:
        rows = []
        for r in S.nws_series(st, limit=120 if st == "KSAC" else 48):
            spd, dirn = r.get("speed_kt"), r.get("direction_deg")
            if spd == 0 and dirn is None:          # calm: training data (IEM) record calm as 0 kt from 0°
                dirn = 0
            rows.append((_ts(r.get("observed_at")), spd, dirn, r.get("pressure_mb"), r.get("temp_f"),
                         r.get("dewpoint_f")))
        asos[st] = rows
    bu = {}
    for b in BUOYS:
        bu[b] = [(_ts(r.get("observed_at")), r.get("speed_kt"), r.get("direction_deg")) for r in S.ndbc_history(b, max_rows=200)]
    fog = {}
    h2 = max(hour - 2, 6)
    for hh in sorted({"08:00", f"{h2:02d}:00", f"{hour:02d}:00", f"{min(hour, 13):02d}:30", f"{hour - 1:02d}:30"}):
        tt = datetime.fromisoformat(f"{d}T{hh}").replace(tzinfo=PT).astimezone(timezone.utc)
        x = FG.fetch_fractions(tt, grid=True) if tt <= now_utc else None
        if x:
            fog[hh] = x
    try:
        hrrr, run_used = _hrrr(d, now_utc, lag)
    except Exception as e:
        print(f"HRRR live fetch failed: {type(e).__name__}: {e}")
        hrrr, run_used = {}, None
    coops = {st: _coops_latest(st, "water_temperature", d) for st, _ in COOPS_WT}
    coops["fp"] = _coops_latest("9414290", "wind", d)
    return {"asos": asos, "buoys": bu, "fog": fog, "hrrr": hrrr, "coops": coops,
            "balloon": {"marine_layer_ft": (balloon or {}).get("marine_layer_ft")}, "hrrr_run": run_used}


# ---------------------------------------------------------------- model
_M = None


def _model():
    global _M
    if _M is None and os.path.exists(MODEL_FILE):
        import joblib
        _M = joblib.load(MODEL_FILE)
    return _M


def calibrated(p, calib):
    """Displayed chance: raw model chance mapped to how often such days really turned good (honest percentages)."""
    if not calib:
        return p
    return float(np.interp(p, calib[0], calib[1]))


def is_eddy(feats):
    """Eddy morning: southerly at Half Moon Bay airport or at the Monterey Bay buoy at 9am."""
    k, b = feats.get("KHAF_south"), feats.get("46042_nw")
    return bool((k is not None and k == k and k > 0.5) or (b is not None and b == b and b < 0))


def _status(p, red, green, eddy, red_eddy):
    """Eddy days: separate (lower) red line and never green, so the rare eddy days that turn on aren't called red."""
    if eddy and red_eddy is not None:
        return "red" if p < red_eddy else "orange"
    return "red" if p < red else "green" if p >= green else "orange"


def hrrr_fallback(feats):
    """Which stand-in model to use when HRRR is missing, or None. Measured 2026-12-22: the full model fed
    blanks for HRRR gets 70% of its greens right; a model trained without it gets 93-94%."""
    gone = lambda c: not isinstance(feats.get(c), (int, float)) or np.isnan(feats[c])
    if not (gone("h_fc_nw_mean") and gone("me_waddell_off_nw_mean")):
        # The beach gridpoint can fail on its own while the other 12 points report. Nothing else
        # notices: mx_*coast still average in Half Moon Bay, so the row looks complete. Measured
        # 2026-12-23: left alone, the full model calls 79 bad days green instead of 23.
        if gone("me_waddell_nw_mean"):
            return "no_beach_point"
        return "no_extras" if any(gone("mx_" + k) for k in ndf2.EXTRA) else None
    return "no_hrrr" if gone("h_eve_nw_mean") else "no_morning_run"


def predict(feats):
    """Every model variant in the bundle → {name: {chance, status, status_old, missing, stand_in}}."""
    M = _model()
    if not M:
        return None
    import pandas as pd
    out = {}
    fb = hrrr_fallback(feats)
    stand_in = (M.get("fallbacks") or {}).get(fb) if fb else None
    for name, v in M["variants"].items():
        v = stand_in or v
        cols = v["columns"]
        X = pd.DataFrame([{c: feats.get(c, NAN) for c in cols}])
        p = float(v["model"].predict_proba(X)[0, 1])
        eddy = is_eddy(feats)
        status = _status(p, v["red_below"], v["green_from"], eddy, v.get("red_below_eddy"))
        status_old = _status(p, v["red_below"], v["green_from"], False, None)
        out[name] = {"chance": round(calibrated(p, v.get("calib")) * 100), "raw_chance": round(p * 100, 1),
                     "status": status, "status_old": status_old, "eddy": eddy, "stand_in": fb if stand_in else None,
                     "missing": [c for c in cols if not isinstance(feats.get(c), (int, float)) or np.isnan(feats.get(c, NAN))]}
    return out


# ---------------------------------------------------------------- similar-years engine (shadow)
ANALOG_FILE = os.path.join(os.path.dirname(__file__), "summer_analog.joblib")
_A = None


def _analog_bundle():
    global _A
    if _A is None and os.path.exists(ANALOG_FILE):
        import joblib
        _A = joblib.load(ANALOG_FILE)
    return _A


def season_profile(history_dir, d, keys, min_days=10):
    """This season's profile: mean of `keys` over the logged 9am inputs from April 1 to the end of last month.
    None before May or with too few logged days (then all training years count equally)."""
    import glob, json
    if d.month < 5 or not history_dir:
        return None
    vals = {}
    for f in sorted(glob.glob(os.path.join(history_dir, f"{d.year}-*.jsonl"))):
        mo = int(os.path.basename(f)[5:7])
        if not 4 <= mo < d.month:
            continue
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            sim = (r.get("summer_ml") or {}).get("sim")
            day = (r.get("summer_ml") or {}).get("date")
            if sim and day and day not in vals:
                vals[day] = sim
    if len(vals) < min_days:
        return None
    return [float(np.nanmean([np.nan if v.get(k) is None else v.get(k) for v in vals.values()])) for k in keys]


def predict_analog(feats, d, history_dir):
    """Similar-years engine: refit with training years weighted by how much they resemble this season so far."""
    A = _analog_bundle()
    if not A:
        return None
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    T = A["table"]; cols = A["columns"]; years = sorted(int(y) for y in T.year.unique())
    cur = season_profile(history_dir, d, A["sim"])
    m = d.month if 5 <= d.month <= 9 else 0
    if cur is None or not m:
        w = {y: 1.0 for y in years}
    else:
        V = np.array([A["profiles"][y][m] for y in years] + [cur], float)
        Z = np.nan_to_num((V - np.nanmean(V, 0)) / (np.nanstd(V, 0) + 1e-9))
        dist = np.sqrt(((Z[:-1] - Z[-1]) ** 2).mean(1))
        w = {y: float(np.exp(-dd ** 2 / (2 * A["sigma"] ** 2))) for y, dd in zip(years, dist)}
    mdl = HistGradientBoostingClassifier(**A["params"]).fit(T[cols], T["good"].astype(int), sample_weight=T["year"].map(w).values)
    X = pd.DataFrame([{c: (NAN if feats.get(c) is None else feats.get(c)) for c in cols}], dtype=float)
    p = float(mdl.predict_proba(X)[0, 1])
    eddy = is_eddy(feats)
    return {"chance": round(calibrated(p, A.get("calib")) * 100), "raw_chance": round(p * 100, 1),
            "status": _status(p, A["red_below"], A["green_from"], eddy, A.get("red_below_eddy")),
            "status_old": _status(p, A["red_below"], A["green_from"], False, None), "eddy": eddy,
            "year_weights": {str(y): round(v, 2) for y, v in w.items()}, "profile_used": cur is not None}


def input_warnings(feats):
    """Inputs whose absence quietly costs accuracy, named so a dropout is visible in the log.

    Queue item 19 stopped being hygiene on 2026-12-19, when `dwp_valley` shipped: its gain is
    measured on the mean of five inland dewpoints and a leave-one-station-out rebuild gives back
    most of it (log loss 0.319 with all five, 0.323-0.330 missing one, against a 0.328 baseline).
    The live mean is taken over whichever stations reported, so a dropout does not blank the
    feature -- it shifts it, silently. This makes that visible.
    """
    out = []
    fb = hrrr_fallback(feats)
    if fb:
        out.append({"input": "hrrr", "have": 0, "want": 1, "note": "forecast data missing (%s); a stand-in trained without it made the call" % fb})
    n = feats.get("dwp_n")
    if n is not None and not (isinstance(n, float) and np.isnan(n)) and n < len(DWP_VALLEY):
        out.append({"input": "dwp_valley", "have": int(n), "want": len(DWP_VALLEY),
                    "note": ("valley dewpoint is averaging %d of %d inland stations; the chance is "
                             "still usable but less well calibrated" % (int(n), len(DWP_VALLEY)))})
    return out


RUN_VERSION = 4   # bump to drop a day's cached 9am shadow call after a fix (see run())


def run(now_pt, raw=None, sounding=None, state=None, history_dir=None):
    """Shadow call for today as of 9am. Computed once per day (cached in state) by the first run after 9:15.

    The cache is keyed on RUN_VERSION as well as the date. Without that, a deploy that lands after
    9:15 leaves the rest of the day running the dict the *previous* code built: on 2026-12-19 the
    dewpoint feature shipped at 10:36 and every record for the remaining 20 hours logged
    `dwp: [null, null]`, `warn: null` and a frozen `present: 79`, which read exactly like a dead
    live fetch. `run_calls` already had this guard (CALLS_VERSION); `run` did not.
    """
    d = now_pt.date()
    if now_pt.hour < 9 or (now_pt.hour == 9 and now_pt.minute < 15):
        return None
    cache = (state or {}).get("summer_ml")
    if cache and cache.get("date") == str(d) and cache.get("v") == RUN_VERSION:
        return cache
    inp = fetch_inputs(d, now_pt.astimezone(timezone.utc), balloon=sounding or (raw or {}).get("sounding"))
    feats = features(inp, d)
    pred = predict(feats)
    try:
        a = predict_analog(feats, d, history_dir)
        if a and pred is not None:
            pred["analog"] = a
    except Exception as e:
        print(f"Similar-years engine failed: {type(e).__name__}: {e}")
    have = sum(1 for v in feats.values() if isinstance(v, (int, float)) and not np.isnan(v))
    res = {"date": str(d), "v": RUN_VERSION, "as_of": "09:00", "hrrr_run": inp.get("hrrr_run"), "features_present": have,
           "features_total": len(feats), "models": pred, "input_warnings": input_warnings(feats),
           "features": {k: (None if isinstance(v, float) and np.isnan(v) else float(v)) for k, v in feats.items()}}
    if state is not None:
        state["summer_ml"] = res
    return res


NUKE_I = 3            # zone index of "nuking" in ZN

# ---------------------------------------------------------------- window outlook for every named call (shadow)
WIN_FILE = os.path.join(os.path.dirname(__file__), "summer_windows.joblib")
CALLS_VERSION = 9              # bump to drop a day's cached calls after a fix
CALL_TIMES = {"morning": (9, 0), "midday": (12, 30), "afternoon": (15, 0), "evening": (17, 0)}
ZN = ("none", "light", "normal", "nuking")
_W = None


def _windows_model():
    global _W
    if _W is None and os.path.exists(WIN_FILE):
        import joblib
        _W = joblib.load(WIN_FILE)
    return _W


def _now_inputs():
    """Live station inputs for the nowcast features, with enough history to compute them as of an earlier call."""
    from . import sources as S
    from . import nowcast as NCm
    return {"buoys": {b: S.ndbc_history(b, max_rows=200) for b in NCm.BUOYS},
            "asos": {s: S.nws_series(s, limit=72) for s in NCm.ASOS}}


def _predict_call(call, feats, now_feats, eddy=None):
    """{windows: {window: {status, rideable_pct, probs, zone_pair}}} for one call from its feature dicts."""
    import pandas as pd
    W = _windows_model()
    if not W or call not in W["calls"]:
        return None
    c = W["calls"][call]
    row = dict(feats or {})
    row.update(now_feats or {})
    X = pd.DataFrame([{k: (NAN if row.get(k) is None else row.get(k)) for k in c["columns"]}], dtype=float)
    eddy = is_eddy(row) if eddy is None else eddy      # eddy flag is the 9am one, as in training
    out = {}
    for w, m in c["windows"].items():
        p = np.zeros(4)
        p[np.array(m["classes"], int)] = m["model"].predict_proba(X)[0]
        ride = float(p[1:].sum())
        status = _status(ride, m["red_below"], m["green_from"], eddy, m.get("red_below_eddy"))
        status_old = _status(ride, m["red_below"], m["green_from"], False, None)
        pz = p[1:] / max(p[1:].sum(), 1e-9)
        top = int(pz.argmax()) + 1
        nb = 2 if top in (1, 3) else (1 if pz[0] > pz[2] else 3)
        st = m.get("strength")
        if st:
            # Planning readout only: expected strength and the chance the window nukes. Neither
            # touches the call -- the status above is unchanged by them.
            raw_nuke = float(p[NUKE_I])
            extra = {"avg_mph": round(float(st["mph_model"].predict(X)[0]), 1),
                     "nuke_pct": round(calibrated(raw_nuke, st.get("nuke_calib")) * 100)}
        else:
            extra = {}
        out[w] = {**extra, "status": status, "status_old": status_old, "rideable_pct": round(calibrated(ride, m.get("calib")) * 100),
                  "raw_rideable_pct": round(ride * 100, 1), "probs": {ZN[i]: round(float(p[i]) * 100) for i in range(4)},
                  "zone_pair": [ZN[i] for i in sorted({top, nb})]}
    missing = sum(1 for k in c["columns"] if row.get(k) is None or (isinstance(row.get(k), float) and np.isnan(row.get(k))))
    return {"windows": out, "eddy": eddy, "inputs_missing": missing, "inputs_total": len(c["columns"])}


def strength_readout(calls):
    """{window: {avg_mph, nuke_pct}} from the most recent call that produced one, plus as_of.

    A planning readout beside the windows -- expected strength and the chance a window nukes.
    It says nothing about whether the day is on: the call stays with whichever engine is in
    charge, and these numbers are not consulted by it. Held-out figures are in the bundle
    (training/windows/build_strength.py); nothing here is read from a typed figure.
    """
    cs = (calls or {}).get("calls") or {}
    for call in reversed(list(CALL_TIMES)):           # evening, afternoon, midday, morning
        r = cs.get(call)
        if not r:
            continue
        wins = {w: {"avg_mph": v["avg_mph"], "nuke_pct": v["nuke_pct"]}
                for w, v in (r.get("windows") or {}).items() if v.get("avg_mph") is not None}
        if wins:
            return {"call": call, "as_of": r.get("as_of"), "windows": wins,
                    "note": "Expected strength and the chance it nukes, for planning. "
                            "Not part of the call."}
    return None


def run_calls(now_pt, state, morning=None):
    """Shadow window outlook for every call that has passed today, each computed once as of its call time.
    morning: today's run() result (its 9am features feed the morning call)."""
    d = now_pt.date()
    cache = (state or {}).get("summer_calls")
    if not cache or cache.get("date") != str(d) or cache.get("v") != CALLS_VERSION:
        cache = {"date": str(d), "v": CALLS_VERSION, "calls": {}}
    due = [c for c, (hh, mm) in CALL_TIMES.items()
           if c not in cache["calls"] and now_pt >= now_pt.replace(hour=hh, minute=mm, second=0, microsecond=0) + timedelta(minutes=15)]
    if not due:
        return cache
    from . import nowcast as NCm
    now_in = None
    for call in due:
        try:
            if call == "morning":
                feats = (morning or {}).get("features")
                if not feats:
                    continue
                res = _predict_call(call, feats, None)
            else:
                if "feats12" not in cache:
                    ml = (morning or {}).get("features") or {}
                    inp = fetch_inputs(d, now_pt.astimezone(timezone.utc), balloon={"marine_layer_ft": ml.get("marine_layer_ft")},
                                       hour=12, lag=0)
                    cache["feats12"] = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in features(inp, d, 12).items()}
                    cache["hrrr_run12"] = inp.get("hrrr_run")
                if now_in is None:
                    now_in = _now_inputs()
                hh, mm = CALL_TIMES[call]
                f_now, used = NCm.features(now_in, now_pt.replace(hour=hh, minute=mm, second=0, microsecond=0))
                res = _predict_call(call, cache["feats12"], {"now_" + k: v for k, v in f_now.items() if k != "doy"},
                                    eddy=is_eddy((morning or {}).get("features") or {}))
                if res:
                    res["now_sources"] = used
            if res:
                res["as_of"] = f"{CALL_TIMES[call][0]}:{CALL_TIMES[call][1]:02d}"
                cache["calls"][call] = res
        except Exception as e:
            print(f"Window call {call} (shadow) failed: {type(e).__name__}: {e}")
    if state is not None:
        state["summer_calls"] = cache
    return cache
