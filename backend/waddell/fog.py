"""Fog / marine-layer clearing from NOAA GOES-West (GOES-18) Clear Sky Mask, CONUS, 2 km, every 5 minutes.

Free and public: s3://noaa-goes18/ABI-L2-ACMC/YYYY/DDD/HH/*.nc (anonymous HTTPS).
We measure the cloudy fraction in a few boxes around Waddell:

    coast     Año Nuevo → Waddell shoreline (the clearing that triggers the wind)
    offshore  fog bank a few miles out (should stay in place on a classic clearing day)
    mbay      northern Monterey Bay off Santa Cruz (eddy fog pushing north)
    hills     coastal hills above Waddell
"""
import math
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

from . import config as C

BUCKET = "https://noaa-goes18.s3.amazonaws.com"
BUCKET_G17 = "https://noaa-goes17.s3.amazonaws.com"   # GOES-West before GOES-18 took over (same -137.2 slot)
G18_START = datetime(2023, 1, 4, tzinfo=timezone.utc)


def bucket_for(dt_utc):
    return BUCKET if dt_utc >= G18_START else BUCKET_G17


# 0.1-degree grid around Waddell for tracking how the fog edge moves (rows south->north, cols west->east)
GRID_LAT = [round(36.80 + 0.1 * i, 2) for i in range(8)]      # 36.8 .. 37.5 (cell south edges)
GRID_LON = [round(-122.90 + 0.1 * j, 2) for j in range(10)]   # -122.9 .. -122.0 (cell west edges)
PRODUCT = "ABI-L2-ACMC"
REGIONS = {                     # lat_min, lat_max, lon_min, lon_max
    "coast":    (37.05, 37.14, -122.34, -122.24),
    "offshore": (37.00, 37.20, -122.70, -122.48),
    "mbay":     (36.86, 36.98, -122.12, -121.92),
    "hills":    (37.10, 37.20, -122.24, -122.12),
}


# ---------------------------------------------------------------- geometry (GOES-R PUG fixed grid)
def latlon_to_xy(lat, lon, proj):
    """Scan angles (radians) for a lat/lon, from the file's goes_imager_projection attributes."""
    req, rpol = proj["semi_major_axis"], proj["semi_minor_axis"]
    H = proj["perspective_point_height"] + req
    lon0 = math.radians(proj["longitude_of_projection_origin"])
    lat, lon = math.radians(lat), math.radians(lon)
    e2 = (req ** 2 - rpol ** 2) / req ** 2
    phic = math.atan((rpol ** 2 / req ** 2) * math.tan(lat))
    rc = rpol / math.sqrt(1 - e2 * math.cos(phic) ** 2)
    sx = H - rc * math.cos(phic) * math.cos(lon - lon0)
    sy = -rc * math.cos(phic) * math.sin(lon - lon0)
    sz = rc * math.sin(phic)
    x = math.asin(-sy / math.sqrt(sx ** 2 + sy ** 2 + sz ** 2))
    y = math.atan(sz / sx)
    return x, y


def region_pixels(xs, ys, proj, box, step=0.005):
    """Pixel (row, col) indices covering a lat/lon box (sampled every `step` degrees)."""
    la0, la1, lo0, lo1 = box
    xs_sorted = xs if xs[0] < xs[-1] else xs[::-1]
    yflip = ys[0] > ys[-1]
    px = set()
    for la in np.arange(la0, la1 + 1e-9, step):
        for lo in np.arange(lo0, lo1 + 1e-9, step):
            x, y = latlon_to_xy(la, lo, proj)
            col = int(np.argmin(np.abs(xs - x)))
            row = int(np.argmin(np.abs(ys - y)))
            px.add((row, col))
    return sorted(px)


def cloud_fractions(nc_bytes, grid=False):
    """Cloudy fraction (0–1) per region from one ACM file (bytes)."""
    import netCDF4
    with netCDF4.Dataset("acm.nc", memory=nc_bytes) as ds:
        xs, ys = ds["x"][:].astype(float), ds["y"][:].astype(float)
        p = ds["goes_imager_projection"]
        proj = {k: float(p.getncattr(k)) for k in
                ("semi_major_axis", "semi_minor_axis", "perspective_point_height", "longitude_of_projection_origin")}
        bcm = ds["BCM"]
        out = {}
        for name, box in REGIONS.items():
            pix = region_pixels(xs, ys, proj, box)
            rows = [r for r, _ in pix]; cols = [c for _, c in pix]
            r0, r1, c0, c1 = min(rows), max(rows) + 1, min(cols), max(cols) + 1
            block = np.ma.filled(bcm[r0:r1, c0:c1].astype(float), np.nan)
            vals = np.array([block[r - r0, c - c0] for r, c in pix])
            vals = vals[np.isfinite(vals)]
            out[name] = round(float(np.mean(vals == 1)), 2) if len(vals) else None
        out["time"] = ds.getncattr("time_coverage_start")
        if grid:
            cells = []
            for la in GRID_LAT:
                for lo in GRID_LON:
                    pix = _grid_pixels(tuple(xs[:3]), len(xs), tuple(ys[:3]), len(ys), tuple(sorted(proj.items())), la, lo, xs, ys)
                    rows = [r for r, _ in pix]; cols = [c for _, c in pix]
                    r0, r1, c0, c1 = min(rows), max(rows) + 1, min(cols), max(cols) + 1
                    block = np.ma.filled(bcm[r0:r1, c0:c1].astype(float), np.nan)
                    vals = np.array([block[r - r0, c - c0] for r, c in pix]); vals = vals[np.isfinite(vals)]
                    cells.append("" if not len(vals) else str(round(float(np.mean(vals == 1)), 2)))
            out["grid"] = ";".join(cells)
    return out


_GP = {}


def _grid_pixels(xk, xn, yk, yn, projk, la, lo, xs, ys):
    key = (xk, xn, yk, yn, projk, la, lo)
    if key not in _GP:
        _GP[key] = region_pixels(xs, ys, dict(projk), (la, la + 0.1, lo, lo + 0.1), step=0.02)
    return _GP[key]


# ---------------------------------------------------------------- S3 listing / download
def list_keys(dt_utc):
    prefix = f"{PRODUCT}/{dt_utc:%Y}/{dt_utc.timetuple().tm_yday:03d}/{dt_utc:%H}/"
    r = requests.get(bucket_for(dt_utc), params={"list-type": "2", "prefix": prefix}, timeout=30)
    r.raise_for_status()
    return re.findall(r"<Key>([^<]+)</Key>", r.text)


def key_time(key):
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    y, doy, hh, mm, ss = map(int, m.groups())
    return datetime(y, 1, 1, hh, mm, ss, tzinfo=timezone.utc) + timedelta(days=doy - 1)


def nearest_key(dt_utc, tol_min=10):
    keys = []
    for h in (dt_utc - timedelta(hours=1), dt_utc):
        try:
            keys += list_keys(h)
        except Exception as e:
            print(f"GOES list failed: {e}")
    keys = [k for k in keys if abs((key_time(k) - dt_utc).total_seconds()) <= tol_min * 60]
    return min(keys, key=lambda k: abs((key_time(k) - dt_utc).total_seconds())) if keys else None


def fetch_fractions(dt_utc, grid=False):
    key = nearest_key(dt_utc)
    if not key:
        return None
    try:
        r = requests.get(f"{bucket_for(dt_utc)}/{key}", timeout=60)
        r.raise_for_status()
        out = cloud_fractions(r.content, grid=grid)
        out["key"] = key.rsplit("/", 1)[-1]
        return out
    except Exception as e:
        print(f"GOES fetch failed: {type(e).__name__}: {e}")
        return None


# ---------------------------------------------------------------- interpretation
def interpret(series):
    """series: list of {"t": "HH:MM", "coast", "offshore", "mbay", "hills"} through the morning (PT)."""
    s = [x for x in series if x.get("coast") is not None]
    if not s:
        return {"state": "unknown", "text": "No satellite data yet."}
    now = s[-1]
    was_foggy = any(x["coast"] >= 0.6 for x in s)
    # Clear since the LAST foggy frame, not the first dip: the cloud mask often drops out for one frame around sunrise
    # (2025-06-25: 0.96 at 6:00, 0.13 at 6:30, 1.0 at 7:30), which read as "clear since 06:30" on a morning that cleared at 11.
    last_fog = max((i for i, x in enumerate(s) if x["coast"] >= 0.6), default=None)
    cleared = None if last_fog is None else next((x["t"] for x in s[last_fog + 1:] if x["coast"] <= 0.3), None)
    eddy_fog = now.get("mbay") is not None and now["mbay"] >= 0.6 and now["coast"] >= 0.5
    bank = now.get("offshore") is not None and now["offshore"] >= 0.6
    if now["coast"] <= 0.3 and bank:
        state, text = "clearing", (f"Coast clear{' since ' + cleared if cleared else ''} with the fog bank holding offshore: "
                                   "the classic Año Nuevo clearing pattern.")
    elif now["coast"] <= 0.3:
        state, text = "clear", "Coast and offshore both clear: no marine layer to drive the clearing pattern."
    elif eddy_fog:
        state, text = "eddy_fog", "Fog filling northern Monterey Bay and the coast: eddy pushing north, a warning sign."
    else:
        state, text = "fogged_in", f"Coast still fogged in ({int(now['coast'] * 100)}% cloud over Año Nuevo–Waddell)."
    return {"state": state, "text": text, "cleared_at": cleared, "coast": now["coast"], "offshore": now.get("offshore"),
            "mbay": now.get("mbay"), "as_of": now["t"]}
