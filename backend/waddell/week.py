"""The week ahead: chance of a good day at Waddell, 1 to 7 days out. Owner's Week tab, 2027-01-01.

Once a day, from the 12Z runs (out by about noon Pacific): NOAA's ensemble mean (GEFS) and GFS, ECMWF's open data,
and NOAA's wave forecast. Read in small byte ranges, no keys. April to September days use the summer models (good =
16.7 mph for 2 hours); October to March days use the winter ones (that, plus clearing wind from the northwest without
big gusts). Each was scored on seasons it had not seen; those scores travel in the bundle and are what the page shows.

It never touches today's or tomorrow's call. Trainer: training/week_ahead/train_week.py, which builds its table with
the same functions as here. Results: claude/week-ahead-2027-01-01.md. Off switch: WADDELL_WEEK=off.
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import requests

FILE = os.path.join(os.path.dirname(__file__), "week.joblib")
AI_FILE = os.path.join(os.path.dirname(__file__), "week_aifs.joblib")   # April to September, 2 to 7 days out: see aifs_features
ON = os.environ.get("WADDELL_WEEK", "on") == "on"
LEADS, KEEP = range(8), 7                       # day 0 is read only for the day-to-day changes; runs kept for the page
NOAA_ONLY_AFTER = 23                            # UTC hour: stop waiting for a late ECMWF run

GE = ["PRMSL:mean sea level", "TMP:2 m above ground", "RH:2 m above ground", "TMAX:2 m above ground", "UGRD:10 m above ground",
      "VGRD:10 m above ground", "HGT:500 mb", "TMP:850 mb", "TMP:925 mb", "UGRD:925 mb", "VGRD:925 mb", "TCDC:entire atmosphere"]
GF = ["PRMSL:mean sea level", "TMP:2 m above ground", "UGRD:10 m above ground", "VGRD:10 m above ground", "HPBL:surface", "TMP:925 mb"]
EC = [("msl", None), ("10u", None), ("10v", None), ("2t", None), ("t", "850"), ("t", "925"), ("gh", "500"), ("u", "925"), ("v", "925")]
WV = ["HTSGW", "PERPW", "DIRPW"]
# name: fields, grid step, first and last latitude, first and last longitude, address
GRID = {"ge": (GE, .5, (44, 32), (224, 246), "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/12/atmos/pgrb2ap5/geavg.t12z.pgrb2a.0p50.f{h:03d}"),
        "gf": (GF, .25, (42, 34), (232, 242), "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/12/atmos/gfs.t12z.pgrb2.0p25.f{h:03d}")}
WAVE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/12/wave/gridded/gfswave.t12z.wcoast.0p16.f{h:03d}.grib2"
ECMWF = "https://storage.googleapis.com/ecmwf-open-data/{d}/12z/ifs/0p25/oper/{d}120000-{h}h-oper-fc"
AIFS = "https://storage.googleapis.com/ecmwf-open-data/{d}/12z/aifs-single/0p25/oper/{d}120000-{h}h-oper-fc"
AI = [("10u", None), ("10v", None), ("msl", None), ("u", "925"), ("v", "925"), ("t", "850")]
SEA = {"46012": (37.356, -122.881), "waddell": (37.08, -122.35)}
P = dict(wad=(37.05, -122.38), bod=(38.3, -123.4), sur=(36.3, -122.1), sfo=(37.62, -122.4), sac=(38.5, -121.5), mod=(37.62, -120.95),
         fat=(36.8, -119.7), rbl=(40.2, -122.2), acv=(41, -124.1), mry=(36.6, -121.9), rno=(39.5, -119.8), ton=(38, -117.2), off=(38, -130), soc=(34, -120))


# ---------- inputs, the same for training and live ----------
def _ix(p, top, left, step):
    la, lo = P[p]
    return round((top - la) / step), round((lo + 360 - left) / step)


def _nw(u, v):                                  # wind along the northwest line, mph
    return -(v * np.cos(np.radians(315)) + u * np.sin(np.radians(315))) * 2.23694


def _f(x):
    return (x - 273.15) * 1.8 + 32


def features(ge, gf, ec, run, k):
    """One day's inputs. ge, gf: fields by lead (leads 0-7 first); ec the same or None; k days after the run."""
    def one(k):
        G = lambda i, p: float(ge[(k, i) + _ix(p, 44, 224, .5)])
        F = lambda i, p: float(gf[(k, i) + _ix(p, 42, 232, .25)])
        pr = lambda p: G(0, p) / 100
        f = {}
        for p in ("wad", "bod", "sur"):
            f["nw_" + p], f["gnw_" + p] = _nw(G(4, p), G(5, p)), _nw(F(2, p), F(3, p))
        f["nw925"] = _nw(G(9, "wad"), G(10, "wad"))
        for a, b in (("sfo", "sac"), ("acv", "mry"), ("sfo", "rno"), ("off", "sac"), ("sfo", "ton"), ("sfo", "soc")):
            f[f"p_{a}_{b}"] = pr(a) - pr(b)
        f["p_off"] = pr("off")
        f["gp_sfo_sac"], f["gp_sfo_mod"] = (F(0, "sfo") - F(0, "sac")) / 100, (F(0, "sfo") - F(0, "mod")) / 100
        for p in ("sac", "fat", "rbl"):
            f["tx_" + p] = _f(G(3, p))
        f["heat"], f["t925_sac"], f["t850_wad"] = _f(G(1, "sac")) - _f(G(1, "wad")), _f(G(8, "sac")), _f(G(7, "wad"))
        f["inv"], f["ginv"], f["hpbl"] = _f(G(8, "wad")) - _f(G(1, "wad")), _f(F(5, "wad")) - _f(F(1, "wad")), F(4, "wad")
        f["z_wad"], f["z_grad"], f["z_ns"] = G(6, "wad") / 10, (G(6, "off") - G(6, "rno")) / 10, (G(6, "acv") - G(6, "soc")) / 10
        f["rh"], f["cloud"], f["nw_slope"] = G(2, "sac"), G(11, "wad"), f["nw_bod"] - f["nw_sur"]
        f["ns"], f["ew"] = G(5, "wad") * 2.237, G(4, "wad") * 2.237
        return f
    now, before = one(k), one(k - 1)
    r = {"f_" + n: v for n, v in now.items()}
    r.update({"d_" + n: now[n] - before[n] for n in ("p_sfo_sac", "p_off_sac", "tx_sac", "nw_bod", "t850_wad", "z_wad")})
    if ec is not None:
        g = lambda i, p: float(ec[(k, i) + _ix(p, 44, 224, .5)])
        pr = lambda p: g(0, p) / 100
        r.update(e_wad=_nw(g(1, "wad"), g(2, "wad")), e_bod=_nw(g(1, "bod"), g(2, "bod")), e_sur=_nw(g(1, "sur"), g(2, "sur")),
                 e_925=_nw(g(7, "wad"), g(8, "wad")), e_ss=pr("sfo") - pr("sac"), e_am=pr("acv") - pr("mry"), e_os=pr("off") - pr("sac"),
                 e_st=pr("sfo") - pr("ton"), e_tsac=_f(g(3, "sac")), e_heat=_f(g(3, "sac")) - _f(g(3, "wad")), e_850=_f(g(4, "wad")),
                 e_inv=_f(g(5, "wad")) - _f(g(3, "wad")), e_z=g(6, "wad") / 10, e_zns=(g(6, "acv") - g(6, "soc")) / 10, e_zg=(g(6, "off") - g(6, "rno")) / 10)
    doy = (run + timedelta(days=k)).timetuple().tm_yday
    r["s1"], r["c1"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    return r


def aifs_features(a):
    """ECMWF's AI model (AIFS) at the points the models use. a: value by "field_place", such as 10u_wad. On file from March 2024 only, so
    it has its own models, averaged with the ones above. Held out on 2024 to 2026: claude/global-models-tomorrow-week-2027-01-02.md."""
    r = {"a_" + p: _nw(a["10u_" + p], a["10v_" + p]) for p in ("wad", "bod", "sur")}
    r.update(a_925=_nw(a["u925_wad"], a["v925_wad"]), a_grad=(a["msl_sfo"] - a["msl_sac"]) / 100, a_ns=(a["msl_acv"] - a["msl_mry"]) / 100, a_t850=a["t850_wad"] - 273.15)
    return r


def wind_from(gf, k):
    i, j = _ix("wad", 42, 232, .25)
    u, v = float(gf[k, 2, i, j]), float(gf[k, 3, i, j])
    return round((np.degrees(np.arctan2(-u, -v))) % 360)


# ---------- reading the runs ----------
_local, _decode = threading.local(), threading.Lock()


class Missing(Exception):
    """A file that is not there (yet)."""


def _get(url, span=None, tries=4):
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    for i in range(tries):
        try:
            r = _local.s.get(url, headers={"Range": f"bytes={span[0]}-{span[1]}"} if span else {}, timeout=30)
            if r.status_code == 404:
                raise Missing(url)
            if r.status_code == (206 if span else 200):
                return r.content
        except requests.RequestException:
            pass
        time.sleep(1 + i)
    raise RuntimeError(f"no answer from {url}")


def _grib(raw):
    import pygrib
    with _decode:
        return pygrib.fromstring(raw)


def _spans(url, fields):
    """Byte range of each NOAA field, from the run's own index."""
    rows = [x.split(":") for x in _get(url + ".idx").decode().strip().split("\n")]
    out = []
    for f in fields:
        j = next((j for j, x in enumerate(rows) if f in (x[3], x[3] + ":" + x[4])), None)
        out.append(None if j is None else (int(rows[j][1]), int(rows[j + 1][1]) - 1 if j + 1 < len(rows) else ""))
    return out


def _noaa(src, d, k):
    fields, st, la, lo, url = GRID[src]
    u, ny, nx = url.format(d=d, h=9 + 24 * k), int((la[0] - la[1]) / st) + 1, int((lo[1] - lo[0]) / st) + 1
    out = np.full((len(fields), ny, nx), np.nan, "f4")
    for i, span in enumerate(_spans(u, fields)):
        if span:
            v = _values(_get(u, span), 90, 0, int(360 / st))
            a, c = int((90 - la[0]) / st), int(lo[0] / st)
            out[i] = v[a:a + ny, c:c + nx]
    return out


def _values(raw, top, left, ni):
    """A global field as rows from the north pole, starting at the longitude it says it does."""
    g = _grib(raw)
    with _decode:
        if g["latitudeOfFirstGridPointInDegrees"] != top or g["Ni"] != ni or (left is not None and g["longitudeOfFirstGridPointInDegrees"] != left):
            raise RuntimeError("the forecast grid has changed")
        v = np.ma.filled(np.ma.asarray(g["values"], "f8"), np.nan).reshape(-1, ni)
        return v if left is not None else (v, g["longitudeOfFirstGridPointInDegrees"])


def _ecmwf(d, k):
    u = ECMWF.format(d=d, h=12 + 24 * k)
    rows = [json.loads(x) for x in _get(u + ".index").decode().strip().split("\n")]
    la, lo = np.arange(44, 31.9, -.5), np.arange(224, 246.1, .5)
    out = np.full((len(EC), len(la), len(lo)), np.nan, "f4")
    for i, (name, level) in enumerate(EC):
        x = next((x for x in rows if x["param"] == name and x.get("levelist") == level), None)
        if x:
            v, left = _values(_get(u + ".grib2", (x["_offset"], x["_offset"] + x["_length"] - 1)), 90, None, 1440)
            out[i] = v[np.ix_(np.rint((90 - la) / .25).astype(int), np.rint(((lo - left) % 360) / .25).astype(int))]
    return out


def _aifs(d, k):
    u, out = AIFS.format(d=d, h=12 + 24 * k), {}
    rows = [json.loads(x) for x in _get(u + ".index").decode().strip().split("\n")]
    for name, level in AI:
        x = next(x for x in rows if x["param"] == name and x.get("levelist") == level)
        v, left = _values(_get(u + ".grib2", (x["_offset"], x["_offset"] + x["_length"] - 1)), 90, None, 1440)
        for p in ("wad", "bod", "sur", "sfo", "sac", "acv", "mry"):
            la, lo = P[p]
            out[f"{name}{level or ''}_{p}"] = float(v[round((90 - la) / .25), round(((lo - left) % 360) / .25) % 1440])
    return aifs_features(out)


def _wave(d, k):
    u, r = WAVE.format(d=d, h=9 + 24 * k), {}
    for f, span in zip(WV, _spans(u, WV)):
        g = _grib(_get(u, span))
        with _decode:
            v, (la, lo) = np.ma.asarray(g["values"]), g.latlons()
        lo = (lo + 180) % 360 - 180
        for n, (a, o) in SEA.items():
            q = np.where(np.ma.getmaskarray(v) | (np.ma.getdata(v) > 9000), 9e9, (la - a) ** 2 + ((lo - o) * .8) ** 2)
            r[f, n] = float(np.ma.getdata(v).flat[int(np.argmin(q))])
    return r


def ready(d, hour):
    """Are the last files of this run out? Returns "all", "noaa" or None (wait)."""
    def there(u):
        try:
            return bool(_get(u, tries=1))
        except (Missing, RuntimeError):
            return False
    last = max(LEADS)
    if not all(there(u) for u in (GRID["ge"][4].format(d=d, h=9 + 24 * last) + ".idx", GRID["gf"][4].format(d=d, h=9 + 24 * last) + ".idx")):
        return None
    return "all" if there(ECMWF.format(d=d, h=12 + 24 * last) + ".index") else "noaa" if hour >= NOAA_ONLY_AFTER else None


def read(run, ecmwf=True):
    """Every field the models use, for one run. NOAA's two are required; ECMWF and the waves are not."""
    d = run.strftime("%Y%m%d")
    with ThreadPoolExecutor(12) as ex:
        ge, gf = [ex.submit(_noaa, "ge", d, k) for k in LEADS], [ex.submit(_noaa, "gf", d, k) for k in LEADS]
        ec = [ex.submit(_ecmwf, d, k) for k in LEADS] if ecmwf else []
        wv = {k: ex.submit(_wave, d, k) for k in LEADS if k}
        ai = {k: ex.submit(_aifs, d, k) for k in LEADS if k > 1 and part(run + timedelta(days=k)) == "summer"} if os.path.exists(AI_FILE) else {}
        out = {"ge": np.stack([x.result() for x in ge]), "gf": np.stack([x.result() for x in gf]), "ec": None, "wave": {}, "ai": {}}
        try:
            out["ec"] = np.stack([x.result() for x in ec]) if ec else None
        except Exception as e:
            print(f"Week ahead: no ECMWF ({type(e).__name__}), using the NOAA-only models")
        for k, x in ai.items():
            try:
                out["ai"][k] = x.result()
            except Exception as e:
                print(f"Week ahead: no AIFS for day {k} ({type(e).__name__}), using the other models alone")
        for k, x in wv.items():
            try:
                out["wave"][k] = x.result()
            except Exception as e:
                print(f"Week ahead: no waves for day {k} ({type(e).__name__})")
    return out


# ---------- the forecast ----------
_M = _A = None


def bundle():
    global _M
    if _M is None and os.path.exists(FILE):
        import joblib
        _M = joblib.load(FILE)
    return _M


def ai_models():
    global _A
    if _A is None and os.path.exists(AI_FILE):
        import joblib
        _A = joblib.load(AI_FILE)["models"]
    return _A or {}


def part(day):
    return "summer" if 4 <= day.month <= 9 else "winter"


def predict(B, x, day, k):
    """(chance 0-1, mph held for 2 hours). Uses the NOAA-only models when any ECMWF input is missing."""
    full = all(np.isfinite(x.get(c, np.nan)) for c in B["ecmwf_inputs"])
    m = B["models"][part(day), k, "full" if full else "noaa"]
    X = np.array([[x.get(c, np.nan) for c in m["columns"]]], float)
    G = np.array([[{**x, "k": k}.get(c, np.nan) for c in m.get("good_columns", m["columns"])]], float)
    return float(np.mean([c.predict_proba(G)[0, 1] for c in m["good"]])), max(0., float(np.mean([c.predict(X)[0] for c in m["mph"]]))), full


def with_aifs(p, x, ai, k):
    """p averaged with the chance from the models that also read AIFS; p itself when any input is missing."""
    m, x = ai_models().get(k), {**x, **(ai or {}), "k": k}
    if m is None or not ai or not all(np.isfinite(x.get(c, np.nan)) for c in m["good_columns"] if c[:2] in ("a_", "e_")):
        return p, False
    X = np.array([[x.get(c, np.nan) for c in m["good_columns"]]], float)
    return (p + float(np.mean([c.predict_proba(X)[0, 1] for c in m["good"]]))) / 2, True


def sea(w):
    """Swell near Waddell and the site's own surf estimate, fed the wave forecast at buoy 46012."""
    from .engine import surf_estimate
    if not w or not all(np.isfinite(v) for v in w.values()):
        return {}
    e = surf_estimate([{"id": "46012", "height_ft": round(w["HTSGW", "46012"] * 3.281, 1), "period_s": w["PERPW", "46012"], "direction_deg": w["DIRPW", "46012"]}])
    return {"surf_ft": [e["low_ft"], e["high_ft"]], "swell_ft": round(w["HTSGW", "waddell"] * 3.281, 1),
            "swell_s": round(w["PERPW", "waddell"]), "swell_deg": round(w["DIRPW", "waddell"])}


def forecast(run, made, ecmwf=True):
    """One run's seven days, as the page and the log read them."""
    B, got, days = bundle(), read(run, ecmwf), []
    for k in range(1, 8):
        day = run + timedelta(days=k)
        x = features(got["ge"], got["gf"], got["ec"], run, k)
        if not np.isfinite(x["f_nw_wad"]) or not np.isfinite(x["f_gnw_wad"]):
            raise RuntimeError(f"NOAA inputs missing for day {k}")
        p, v, full = predict(B, x, day, k)
        p, ai = with_aifs(p, x, got.get("ai", {}).get(k), k) if part(day) == "summer" else (p, False)
        e = B["stats"][part(day)]["mph_err"][k - 1]
        days.append({"date": str(day), "chance_pct": round(p * 100), "chance_raw": round(p, 4), "season": part(day), "ecmwf": full, "aifs": ai,
                     "wind_mph": [round(max(0., v - e), 1), round(v + e, 1)], "wind_deg": wind_from(got["gf"], k),
                     "offshore_nw_mph": round(x["f_nw_wad"], 1), "pressure_mb": round(x["f_p_sfo_sac"], 1),
                     "inland_f": round(x["f_tx_sac"]), **sea(got["wave"].get(k))})
    return {"run": f"{run} 12Z", "made": made.isoformat(timespec="seconds").replace("+00:00", "Z"), "days": days}


def load(path):
    try:
        with open(path) as f:
            w = json.load(f)
        return w if isinstance(w, dict) and w.get("runs") else {"runs": []}
    except (OSError, ValueError):
        return {"runs": []}


def day_one(d, path=None):
    """The chance (0-1) the run of the day before gave day d, April to September only, or None. NDF-2's percentage averages it in."""
    if not ON or part(d) != "summer":
        return None
    for r in load(path or os.path.join(os.environ.get("OUT_DIR", "public"), "week.json"))["runs"]:
        if r["run"][:10] == str(d - timedelta(days=1)):
            x = next((x for x in r["days"] if x["date"] == str(d)), {})
            return x.get("chance_raw", None if x.get("chance_pct") is None else x["chance_pct"] / 100)
    return None


def todo(w, now):
    """Which run to fetch: today's once it can be out, else one recent day that is missing, else nothing."""
    have, today = {r["run"][:10] for r in w["runs"]}, now.date()
    if now.hour >= 19 and str(today) not in have:
        return today
    for n in range(1, KEEP):
        if str(today - timedelta(days=n)) not in have and (today - timedelta(days=n)).isoformat() not in w.get("gave_up", []):
            return today - timedelta(days=n)
    return None


def update(path, log_dir, now=None):
    """Called every tracker run; does real work about once a day. Returns the new run or None."""
    now = now or datetime.now(timezone.utc)
    w, B = load(path), bundle()
    run = todo(w, now) if ON and B else None
    if run is None:
        return None
    late = run < now.date()
    state = ready(run.strftime("%Y%m%d"), 24 if late else now.hour)
    if state is None:
        if not late:
            # today's run is not out: use the wait to fill one missing day instead
            run, late = todo(w, now.replace(hour=0)), True
            state = run and ready(run.strftime("%Y%m%d"), 24)
        if state is None:
            if run and late:
                w.setdefault("gave_up", []).append(str(run))
                w["gave_up"] = w["gave_up"][-KEEP:]
                _save(path, w)
            return None
    # a day filled in later keeps the time it would have come out, and says so in the log
    made = datetime(run.year, run.month, run.day, 20, tzinfo=timezone.utc) if late else now
    got = forecast(run, made, state == "all")
    if late:
        got["filled_in"] = True
    w["runs"] = sorted([r for r in w["runs"] if r["run"] != got["run"]] + [got], key=lambda r: r["run"])[-KEEP:]
    _save(path, w)
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, f"week-{run:%Y-%m}.jsonl"), "a") as f:
        f.write(json.dumps({**got, "model": B["version"]}) + "\n")
    return got


def _save(path, w):
    with open(path + ".tmp", "w") as f:
        json.dump(w, f)
    os.replace(path + ".tmp", path)


def block(path):
    """What goes into status.json as `week`: the latest run, earlier runs' chances, and how well it has scored."""
    w, B = load(path), bundle()
    if not ON or not B or not w["runs"]:
        return None
    last = w["runs"][-1]
    return {**{k: last[k] for k in ("made", "run", "days")},
            "past": [{"run": r["run"][:10], "chances": {d["date"]: d["chance_pct"] for d in r["days"]}} for r in w["runs"][:-1]],
            "trust": {s: B["stats"][s] for s in sorted({d["season"] for d in last["days"]})}, "needs": B["needs"][last["days"][0]["season"]]}
