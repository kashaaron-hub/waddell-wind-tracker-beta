"""Render a page layout against a REAL past in-season day, using the live engine.

The tracker is locked in winter mode from October to March, so neither layout can be looked at
in the state riders will actually use it in until April. This replays a stored summer day through
`engine.build_status()` itself -- the same function the live monitor calls -- by rebuilding the
`raw` dict from the `data` branch instead of fetching it. Nothing about the rules or the rendering
is simulated: only the inputs are historical.

This is the standing "design by replay, not by argument" rule applied to the layout work, and it
reuses `backtest.raw_at()`, which already existed for exactly this job.

**What replays and what does not.** The station rules (WFM-1, WFM-2, NDF-1), the flag, checklist,
gradient, buoy, inversion, eddy and the hourly forecast chart all come through the real code path.
The trained 9am model is injected from the stored `f9_lag2` row for that date rather than refetched
-- same features, same artifact, so the chance and status are the live ones. The window outlook
("shape of the day") and the nowcast need their own live feeds and are left out; a card that would
be empty is better than one filled with a guess.

    python training/replay_page.py --date 2026-07-15 --hour 11 --page index.html --out /tmp/replay
"""
import argparse, csv, io, json, os, shutil, sys
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "backend"))

import pandas as pd

import backtest as BT
from waddell import config as C
from waddell import engine as E
from waddell import engines as ENG
from waddell import summer_ml as SML

PT = ZoneInfo("America/Los_Angeles")
UTC = timezone.utc
DAT = "/tmp/dat"


def station_series(year):
    """Every ASOS the engine asks for, parsed by the backtest's own reader."""
    out = {}
    for sid in C.NWS_STATIONS:
        bare = sid[1:] if sid.startswith("K") else sid
        for path in (f"{DAT}/{year}_{sid}.csv", f"{DAT}/{year}_off_{sid}.csv"):
            if os.path.exists(path):
                out.update(BT.parse_iem(open(path).read()))
                break
    return out


def buoy_rows(year, bid):
    p = f"{DAT}/{year}_{bid}.csv"
    if not os.path.exists(p):
        return []
    def num(v):
        if v in (None, "", "M"):
            return None
        try:
            return float(v)
        except ValueError:
            return v                      # observed_at and anything else textual
    rows = []
    for r in csv.DictReader(open(p)):
        # the CSV round-trip makes everything a string; the engine does arithmetic on these,
        # so coerce back or `gust - spd` raises on two strings that look like numbers.
        rows.append({k: num(v) for k, v in r.items()})
    return rows


def snapshot_full(series_by_id, t, hours=3):
    """Latest value per field per station at time t, merging across the whole lookback.

    `backtest.snapshot()` stops as soon as it has three non-None fields, which is right for the
    live IEM feed (uniform hourly rows) and wrong for the `data` branch, where the archive
    interleaves 5-minute wind-only rows with hourly METARs. There it breaks on
    {speed, direction, observed_at} and never reaches the pressure and temperature one row
    further back -- so a replay silently loses the gradient, inland-heat and inversion checks.
    Left as a local function: the real backtest depends on the original behaviour.
    """
    import bisect
    out = {}
    for sid, series in series_by_id.items():
        times = [x[0] for x in series]
        i = bisect.bisect_right(times, t)
        merged = {}
        j = i - 1
        while j >= 0 and t - times[j] <= timedelta(hours=hours):
            for k, val in series[j][1].items():
                if merged.get(k) is None and val is not None:
                    merged[k] = val
            j -= 1
        if merged:
            out[sid] = merged
    return out


OOF = "/tmp/ml/oof.csv"


def oof_call(d):
    """The OUT-OF-FOLD call for a stored day: trained on the other five seasons, cutoffs nested.

    The replay-bench rule is "every prediction in a replay must be out-of-fold", and it bites
    hardest here: the shipped artifact trained on all six seasons, so asking it about 2026-08-17
    returns 72% where the honest, never-saw-this-year answer is 19%. Replaying the flattering
    number would make every layout look better than it will be in April.
    """
    if not os.path.exists(OOF):
        return None
    t = pd.read_csv(OOF)
    r = t[t.date == str(d)]
    if r.empty:
        return None
    r = r.iloc[0]
    return {"chance": int(r.chance), "status": str(r.status), "actual_good": int(r.good)}


def inject_trained_call(s, d, now_pt):
    """The 9am trained model. Out-of-fold where we have it, per the replay-bench rule."""
    try:
        t = pd.read_pickle("/tmp/ml/f9_live.pkl")
        row = t[t.date == str(d)]
        if row.empty:
            return "no stored feature row for %s" % d
        feats = {c: row.iloc[0][c] for c in t.columns if c not in ("date", "year", "good", "month")}
        pred = SML.predict(feats)
        if not pred:
            return "model returned nothing"
        held = oof_call(d)
        if held:                     # replace the in-sample chance with the honest one
            for v in pred.values():
                v["chance"], v["status"] = held["chance"], held["status"]
                v["raw_chance"] = held["chance"]
            s["replay_truth"] = held
        else:
            print("WARNING: no out-of-fold call for %s -- this prediction is IN-SAMPLE "
                  "and must not be used to judge a layout" % d)
        s["summer_ml"] = {"date": str(d), "v": getattr(SML, "RUN_VERSION", None), "as_of": "09:00",
                          "features": feats, "models": pred, "out_of_fold": bool(held),
                          "input_warnings": SML.input_warnings(feats)}
        return None
    except Exception as e:
        return "%s: %s" % (type(e).__name__, e)


def inject_before_nine(s, d, now_pt):
    """The early / last-night call, through the live code with the download replaced by the stored exports.
    IN-SAMPLE: the shipped model trained on these days, so use it to judge the layout, not the accuracy."""
    import csv
    from waddell import ndf2, summaries
    def stored(day, issued):
        name, kind = (f"{day.year}_hrrr_x.csv", "eve") if issued.hour == 0 else (f"{day.year}lag4_hrrr_x.csv", "run9")
        keys = ("spd_kt", "dir_deg", "mslp_mb", "t_f", "pbl_ft", "solar_wm2", "vis_mi")
        return {("eve", r["valid_pt"], r["point"]): {k: float(r[k]) if r[k] else None for k in keys}
                for r in csv.DictReader(open("/tmp/dat/" + name)) if r["date"] == str(day) and r["kind"] == kind}
    ndf2.fetch_run = stored
    state = {}
    s["before_nine"] = ndf2.before_nine(now_pt, state=state)
    if now_pt.hour >= 17:
        s["ndf2"] = ndf2.run(now_pt, state=state)
    import monitor
    monitor.attach_hybrid(s, state, now_pt)                # the live wiring itself
    if s.get("ndf2"):
        ENG.apply_ndf2(s, now_pt, s["ndf2"])
    return s["before_nine"][0]


def _clean(o):
    """NaN/Infinity out: the browser's JSON.parse rejects them and the page just says no data."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="a past in-season day, YYYY-MM-DD")
    ap.add_argument("--hour", type=int, default=11, help="hour of day, PT")
    ap.add_argument("--minute", type=int, default=0)
    ap.add_argument("--page", default="index.html")   # the view riders now open (2026-12-21)
    ap.add_argument("--out", default="/tmp/replay")
    a = ap.parse_args()

    d = datetime.strptime(a.date, "%Y-%m-%d").date()
    now_pt = datetime(d.year, d.month, d.day, a.hour, a.minute, tzinfo=PT)
    now = now_pt.astimezone(UTC)
    if C.season(d.month, d.day) == "winter":
        print("note: %s is winter by the season rule -- the page will render winter mode" % d)

    nws = station_series(d.year)
    b12 = buoy_rows(d.year, C.BUOY_ID)
    BT.B42 = buoy_rows(d.year, "46042")
    print("stations %d, buoy rows %d, 46042 rows %d" % (len(nws), len(b12), len(BT.B42)))
    if not nws or not b12:
        raise SystemExit("no stored data for %d -- check the `data` branch export" % d.year)

    raw = BT.raw_at(now, nws, b12, {}, None)
    raw["nws"] = snapshot_full(nws, now)            # see snapshot_full: the archive is not uniform
    s = E.build_status(now, raw=raw)
    note = inject_trained_call(s, d, now_pt)
    if now_pt.hour * 60 + now_pt.minute < 9 * 60 + 15:
        s["summer_ml"] = None                       # it does not exist yet at this hour
    if note:
        print("9am model not injected (%s)" % note)
    print("before 9:15 source:", inject_before_nine(s, d, now_pt))
    if now_pt.hour >= 12:                            # the afternoon call, from the stored half-hourly stations
        from later import running
        from waddell import later as LT
        F = running(pd.read_pickle("/tmp/ml/F.pkl")); h = now_pt.hour + now_pt.minute / 60
        row = F[(F.date.astype(str) == str(d)) & (F.h == round(h * 2) / 2)]
        if len(row):
            s["later"] = LT.call({k: float(v) for k, v in row.iloc[0].items() if isinstance(v, (int, float)) and k not in ("truth", "year")},
                                 (s.get("summer_ml") or {}).get("features"), h)
            print("rest of day:", s["later"], "| Bluff now", round(float(row.truth.iloc[0]), 1), "mph")
    print("engine driving the call:", ENG.apply(s, now_pt))
    from waddell import summaries as NOTES
    s["notes"] = NOTES.template_notes(s, s["day_phase"], None)

    s["replay"] = {"date": str(d), "at": now_pt.strftime("%H:%M"),
                   "note": "REPLAY of a stored day. Inputs historical, rules and rendering live."}
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(os.path.join(REPO, "web")):
        src = os.path.join(REPO, "web", f)
        if os.path.isfile(src):
            shutil.copy(src, a.out)              # the icons are binary
    with open(os.path.join(a.out, "status.json"), "w") as fh:
        # NaN is valid in Python's json output and invalid to the browser's JSON.parse, so a
        # single missing feature silently becomes "Could not reach status.json" on the page.
        json.dump(_clean(s), fh, default=str, allow_nan=False)

    print("\nmode      :", s.get("mode"), "| season:", s.get("season"), "| phase:", s.get("phase"))
    print("call      :", s.get("status"), "-", s.get("headline"))
    for mid, m in (s.get("models") or {}).items():
        print("  %-12s %-7s %s" % (mid, m.get("status"), m.get("headline")))
    print("\nwrote %s/status.json -- serve that folder and open %s" % (a.out, a.page))


if __name__ == "__main__":
    main()
