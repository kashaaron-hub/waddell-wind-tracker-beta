"""Build the summer training table with the SAME code the live tracker uses (backend/waddell/summer_ml.features).

Reads the data-branch CSVs (copied to /tmp/dat) into the live input structure, one day at a time.
    python training/summer_model/shared_build.py --out /tmp/ml/f9_shared.pkl [--hrrr-tag lag2]
--hrrr-tag lag2 uses <year>lag2_hrrr.csv (the run published by the 9am call) for anl9/run9; the evening run always
comes from <year>_hrrr.csv.
"""
import argparse
import csv, json, os, sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "backend"))
from waddell import summer_ml as SM  # noqa: E402

D = "/tmp/dat"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def asos(y, st):
    p = f"{D}/{y}_{st}.csv"
    out = []
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            try:
                t = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            except Exception:
                continue
            out.append((t, num(r["sknt"]), num(r["drct"]), num(r["mslp"]), num(r["tmpf"]), num(r.get("dwpf"))))
    return out


def buoy(y, b):
    p = f"{D}/{y}_{b}.csv"
    out = []
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            out.append((datetime.fromisoformat(r["observed_at"].replace("Z", "+00:00")), num(r["speed_kt"]), num(r["direction_deg"])))
    return out


def coops(y, st, prod):
    p = f"{D}/{y}_coops_{st}_{prod}.csv"
    rows = []
    if os.path.exists(p):
        for line in open(p).read().splitlines()[1:]:
            t = line.split(",")
            if len(t) < 2 or t[0].startswith(("Error", "Date")):
                continue
            try:
                ts = datetime.strptime(t[0].strip(), "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            except Exception:
                continue
            rows.append((ts, num(t[1]), num(t[2])) if prod == "wind" else (ts, num(t[1])))
    return rows


def hrrr(y, tag=""):
    p = f"{D}/{y}{tag}_hrrr.csv"
    out = {}
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            out.setdefault(r["date"], {})[(r["kind"], r["valid_pt"], r["point"])] = {k: num(r[k]) for k in ("spd_kt", "dir_deg", "mslp_mb", "t_f")}
    return out


def fog(y):
    p = f"{D}/{y}_fog.csv"
    out = {}
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            out.setdefault(r["date"], {})[r["time_pt"]] = r
    return out


def balloon(y):
    bp = f"/tmp/btr/{y}_days.csv" if y < 2026 else "/tmp/bt2026_v2.csv"
    out = {}
    if os.path.exists(bp):
        for r in csv.DictReader(open(bp)):
            out[r["date"]] = {"marine_layer_ft": r.get("marine_layer_ft")}
    return out


def build(years, truth, hrrr_tag="", hour=9):
    rows = []
    for y in years:
        A = {st: SM.Series(asos(y, st)) for st in SM.ASOS}
        B = {b: SM.Series(buoy(y, b)) for b in SM.BUOYS}
        C = {st: SM.Series(coops(y, st, "water_temperature")) for st, _ in SM.COOPS_WT}
        C["fp"] = SM.Series(coops(y, "9414290", "wind"))
        H = hrrr(y)
        HL = hrrr(y, hrrr_tag) if hrrr_tag else None
        F, BL = fog(y), balloon(y)
        d = date(y, 3, 1)
        while d <= date(y, 9, 30):
            k = str(d)
            if k in truth:
                hh = dict(H.get(k, {}))
                if HL is not None:   # morning kinds from the lagged run; evening run unchanged
                    hh = {key: v for key, v in hh.items() if key[0] == "eve"}
                    hh.update(HL.get(k, {}))
                inp = {"asos": A, "buoys": B, "coops": C, "fog": F.get(k, {}), "hrrr": hh, "balloon": BL.get(k, {})}
                f = SM.features(inp, d, hour)
                f.update({"date": k, "year": y, "good": int(truth[k])})
                rows.append(f)
            d += timedelta(1)
    return pd.DataFrame(rows)


GOOD_MPH, GOOD_MINUTES, GOOD_FROM, GOOD_TO = 16.7, 120, 10, 19


def labels_from_truth(dirpath):
    """good = at least GOOD_MINUTES above GOOD_MPH between 10:00 and 19:00.

    Read straight from the Bluff traces, same rule as feat.good. Copying labels from
    another table is what let 55 stale ones sit under every measurement in Dec 2026.
    """
    import glob as _glob
    A = {}
    for f in sorted(_glob.glob(os.path.join(dirpath, "ikitesurf_bluff_*.json"))):
        if "bigcharts" in f:
            continue
        A.update(json.load(open(f)))
    out = {}
    for d, v in A.items():
        m = v.get("mph")
        if not m:
            continue
        w, sp = len(m), v.get("span_h", 24.0)
        mins = sum(1 for x in range(w)
                   if GOOD_FROM <= x / w * sp < GOOD_TO and m[x] is not None and m[x] >= GOOD_MPH)
        out[d] = (mins * (sp * 60 / w)) >= GOOD_MINUTES
    print(f"labels: {len(out)} days computed from {dirpath}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hrrr-tag", default="")
    ap.add_argument("--years", default="2021-2026")
    ap.add_argument("--hour", type=int, default=9)
    ap.add_argument("--truth", default="",
                    help="directory holding ikitesurf_bluff_*.json (the truth branch checkout). "
                         "Labels are computed from these, not copied from another table.")
    a = ap.parse_args()
    y0, y1 = map(int, a.years.split("-"))
    truth = labels_from_truth(a.truth) if a.truth else None
    if truth is None:
        # 2026-12-15: copying labels from f9b.pkl is what let 55 stale labels sit under every
        # measurement for three days -- f9b had never been rebuilt after a truth fix, and nothing
        # compared the two. Compute from the truth files; fall back only with a loud warning.
        print("WARNING: no --truth given, copying labels from f9b.pkl. These may be stale; "
              "pass --truth <dir of ikitesurf_bluff_*.json> instead.")
        ref = pd.read_pickle("/tmp/ml/f9b.pkl")
        truth = dict(zip(ref.date, ref.good))
    df = build(range(y0, y1 + 1), truth, a.hrrr_tag, a.hour)
    df.to_pickle(a.out)
    print(len(df), "days", df.shape[1], "columns")
