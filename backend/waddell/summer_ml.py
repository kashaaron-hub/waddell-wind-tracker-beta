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

PT = ZoneInfo("America/Los_Angeles")
ASOS = ("KHAF", "KMRY", "KWVI", "KSFO", "KOAK", "KSQL", "KSAC", "KLVK", "KSJC", "KSNS", "KMOD", "KACV", "KRBL")
WIND_ST = ("KHAF", "KMRY", "KWVI", "KSFO", "KOAK", "KSQL")
BUOYS = ("46012", "46042", "46026")
HRRR_POINTS = ("b46012", "b46042", "b46026", "waddell_off", "anonuevo_off", "waddell", "hmb")
COOPS_WT = (("9413450", "wt_mry"), ("9414290", "wt_sf"), ("9413745", "wt_sc"))
GLAT = [round(36.80 + 0.1 * i, 2) for i in range(8)]
GLON = [round(-122.90 + 0.1 * j, 2) for j in range(10)]
HOUR = 9
LAG_H = 2                      # HRRR run used at the 9am call: 7am (the 9am run is published around 10:30)
MODEL_FILE = os.path.join(os.path.dirname(__file__), "summer_ml.joblib")
NAN = float("nan")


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
            v = self.r[j][i]
            if v is not None:
                return v, self.r[j]
            j -= 1
        return None, None

    def maxin(self, t0, t1, i):
        a = bisect.bisect_left(self.t, t0)
        b = bisect.bisect_right(self.t, t1)
        vals = [self.r[k][i] for k in range(a, b) if self.r[k][i] is not None]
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
def features(inp, d):
    """inp (normalised inputs for day d):
        asos:   {station: [(t_utc, speed_kt, dir_deg, mslp_mb, temp_f), ...]}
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
    t = datetime(d.year, d.month, d.day, HOUR, 0, tzinfo=PT).astimezone(timezone.utc)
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
    f["band_ratio"] = beach / max(off, 1) if not np.isnan(beach) and not np.isnan(off) else NAN
    f["band_diff"] = beach - off

    g7 = gridstats(F.get("07:00"))
    g9 = gridstats(F.get("09:00") or F.get("09:30"))
    for nm, g in (("g9", g9), ("g7", g7)):
        for i, lab in enumerate(("tot", "lon", "lat", "near", "far")):
            f[f"{nm}_{lab}"] = g[i] if g else NAN
    if g7 and g9:
        f["fog_move_east"] = g9[1] - g7[1]; f["fog_move_north"] = g9[2] - g7[2]
        f["fog_tot_change"] = g9[0] - g7[0]; f["fog_near_change"] = g9[3] - g7[3]
    else:
        f["fog_move_east"] = f["fog_move_north"] = f["fog_tot_change"] = f["fog_near_change"] = NAN
    r9 = F.get("09:00") or F.get("08:30")
    r7 = F.get("07:00")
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


def _hrrr(d, now_utc):
    """HRRR values for day d from the run published by the 9am call (7am run; earlier runs if missing) and the
    00Z run (evening before). Returns {(kind, 'HH:MM', point): {...}} and the run used."""
    import hrrr_history as HR
    out, used = {}, None
    nine = datetime(d.year, d.month, d.day, HOUR, tzinfo=PT).astimezone(timezone.utc)
    for lag in (LAG_H, LAG_H + 1, LAG_H + 2):
        run = nine - timedelta(hours=lag)
        rows = []
        for kind, fh in [("anl9", lag)] + [("run9", x + lag) for x in (4, 5, 6, 7)]:
            blob = HR.fetch(run, fh)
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


def fetch_inputs(d, now_utc, balloon=None):
    """Live inputs for day d (call any time after ~9:15 PT). balloon: the engine's parsed sounding."""
    from . import sources as S
    from . import fog as FG
    asos = {}
    for st in ASOS:
        rows = []
        for r in S.nws_series(st, limit=120 if st == "KSAC" else 48):
            spd, dirn = r.get("speed_kt"), r.get("direction_deg")
            if spd == 0 and dirn is None:          # calm: training data (IEM) record calm as 0 kt from 0°
                dirn = 0
            rows.append((_ts(r.get("observed_at")), spd, dirn, r.get("pressure_mb"), r.get("temp_f")))
        asos[st] = rows
    bu = {}
    for b in BUOYS:
        bu[b] = [(_ts(r.get("observed_at")), r.get("speed_kt"), r.get("direction_deg")) for r in S.ndbc_history(b, max_rows=200)]
    fog = {}
    for hh in ("07:00", "08:00", "09:00"):
        tt = datetime.fromisoformat(f"{d}T{hh}").replace(tzinfo=PT).astimezone(timezone.utc)
        x = FG.fetch_fractions(tt, grid=True) if tt <= now_utc else None
        if x:
            fog[hh] = x
    try:
        hrrr, run_used = _hrrr(d, now_utc)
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


def predict(feats):
    """Every model variant in the bundle → {name: {chance, status, missing}}."""
    M = _model()
    if not M:
        return None
    import pandas as pd
    out = {}
    for name, v in M["variants"].items():
        cols = v["columns"]
        X = pd.DataFrame([{c: feats.get(c, NAN) for c in cols}])
        p = float(v["model"].predict_proba(X)[0, 1])
        status = "red" if p < v["red_below"] else "green" if p >= v["green_from"] else "orange"
        out[name] = {"chance": round(p * 100), "status": status,
                     "missing": [c for c in cols if not isinstance(feats.get(c), (int, float)) or np.isnan(feats.get(c, NAN))]}
    return out


def run(now_pt, raw=None, sounding=None, state=None):
    """Shadow call for today as of 9am. Computed once per day (cached in state) by the first run after 9:15."""
    d = now_pt.date()
    if now_pt.hour < 9 or (now_pt.hour == 9 and now_pt.minute < 15):
        return None
    cache = (state or {}).get("summer_ml")
    if cache and cache.get("date") == str(d):
        return cache
    inp = fetch_inputs(d, now_pt.astimezone(timezone.utc), balloon=sounding or (raw or {}).get("sounding"))
    feats = features(inp, d)
    pred = predict(feats)
    have = sum(1 for v in feats.values() if isinstance(v, (int, float)) and not np.isnan(v))
    res = {"date": str(d), "as_of": "09:00", "hrrr_run": inp.get("hrrr_run"), "features_present": have,
           "features_total": len(feats), "models": pred,
           "features": {k: (None if isinstance(v, float) and np.isnan(v) else round(float(v), 3)) for k, v in feats.items()}}
    if state is not None:
        state["summer_ml"] = res
    return res
