"""Check the derived training tables against the truth files they are built from.

Nothing did this before 2026-12-15, and that gap let 55 stale labels and a badly wrong
`F.pkl` sit under every measurement taken over three days: `shared_build.py` copied labels
from `f9b.pkl` rather than computing them, and `F.pkl` had never been rebuilt after a truth
fix. The station gate caught the symptom but pointed at the screenshots, because the scan
read `F.pkl` and treated it as the stored truth.

Run it after any truth change, any table rebuild, and in the daily run.

    python training/check_tables.py --truth /tmp/tr --tables /tmp/ml
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

GOOD_MPH, GOOD_MINUTES, GOOD_FROM, GOOD_TO = 16.7, 120, 10, 19
LABEL_TABLES = ["f9_lag2.pkl", "f9b.pkl", "f10.pkl", "f11.pkl", "f12.pkl"]
SEASON = (4, 9)


def truth_traces(dirpath):
    A = {}
    for f in sorted(glob.glob(os.path.join(dirpath, "ikitesurf_bluff_*.json"))):
        if "bigcharts" in f:
            continue
        A.update(json.load(open(f)))
    return A


def label(v):
    m = v.get("mph")
    if not m:
        return None
    w, sp = len(m), v.get("span_h", 24.0)
    mins = sum(1 for x in range(w)
               if GOOD_FROM <= x / w * sp < GOOD_TO and m[x] is not None and m[x] >= GOOD_MPH)
    return int((mins * (sp * 60 / w)) >= GOOD_MINUTES)


def at_hour(v, h):
    m = v.get("mph")
    if not m:
        return np.nan
    m = np.array([np.nan if x is None else x for x in m], float)
    hr = np.arange(len(m)) / len(m) * v.get("span_h", 24.0)
    return m[int(np.argmin(np.abs(hr - h)))]


def absent_days(want, have):
    """Labelled truth days with no row at all in a table.

    Coverage is ALWAYS judged in season, with or without --season-only. These are summer
    feature tables; a December truth day having no row in one is correct, not drift. The
    first version of this check honoured --season-only here too and so reported 949 absent
    days on a full-year run -- 840 of them winter days that were never meant to be there,
    which would have buried the 109 that matter.
    """
    have = set(have)
    return sorted(d for d in want
                  if d not in have and SEASON[0] <= int(d[5:7]) <= SEASON[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True, help="checkout of the truth branch")
    ap.add_argument("--tables", required=True, help="directory of training tables")
    ap.add_argument("--season-only", action="store_true",
                    help="check Apr-Sep rows only (what the scoreboard uses)")
    a = ap.parse_args()
    A = truth_traces(a.truth)
    want = {d: label(v) for d, v in A.items() if label(v) is not None}
    bad = 0

    for name in LABEL_TABLES:
        p = os.path.join(a.tables, name)
        if not os.path.exists(p):
            continue
        t = pd.read_pickle(p)
        t["date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
        if a.season_only:
            t = t[pd.to_datetime(t.date).dt.month.between(*SEASON)]
        t = t.set_index("date")
        rows = [d for d in t.index if d in want]
        wrong = [d for d in rows if int(want[d]) != int(t.loc[d, "good"])]
        miss = [d for d in t.index if d not in want]
        # The other direction, and the one that was blind until 2026-12-20: truth days with NO
        # ROW AT ALL. The check above only ever looked at rows that exist, so 109 labelled summer
        # days sat outside every training table for weeks while this printed "1122/1122 match
        # truth". The table is a snapshot; the truth files keep growing (the 12-15 re-read added
        # over a thousand days of gust and lull), and nothing rebuilt the table to match. That is
        # staleness, not a blocker -- but silence is what let it last.
        absent = absent_days(want, t.index)
        flag = "FAIL" if (wrong or absent) else "ok  "
        print(f"{flag} {name:<14} labels: {len(rows) - len(wrong)}/{len(rows)} match truth"
              + (f" · WRONG: {len(wrong)}" if wrong else "")
              + (f" · {len(miss)} rows with no truth" if miss else "")
              + (f" · {len(absent)} TRUTH DAYS WITH NO ROW" if absent else ""))
        if absent:
            bad += 1
            byy = {}
            for d in absent:
                byy[d[:4]] = byy.get(d[:4], 0) + 1
            print("     labelled days this table never saw, by year: "
                  + ", ".join(f"{y}: {n}" for y, n in sorted(byy.items())))
            print("     rebuild it: training/summer_model/shared_build.py --truth <truth dir>")
        if wrong:
            bad += 1
            by = {}
            for d in wrong:
                by[d[:7]] = by.get(d[:7], 0) + 1
            print(f"     by month: {dict(sorted(by.items()))}")
            print(f"     first few: {sorted(wrong)[:8]}")

    fp = os.path.join(a.tables, "F.pkl")
    if os.path.exists(fp):
        F = pd.read_pickle(fp)
        F["date"] = pd.to_datetime(F["date"]).dt.strftime("%Y-%m-%d")
        piv = F.pivot(index="date", columns="h", values="truth")
        hrs = [h for h in piv.columns if 10 <= h <= 18]
        rows, gaps = [], []
        for d in piv.index:
            if d not in A:
                continue
            a_ = np.array([at_hour(A[d], h) for h in hrs])
            b_ = piv.loc[d, hrs].values.astype(float)
            m = ~np.isnan(a_) & ~np.isnan(b_)
            if m.sum() >= 4:
                rows.append(d)
                gaps.append(float(np.mean(np.abs(a_[m] - b_[m]))))
        gaps = np.array(gaps)
        off = [(rows[i], round(gaps[i], 1)) for i in np.argsort(-gaps)[:8] if gaps[i] > 3]
        worst_month = {}
        for d, g in zip(rows, gaps):
            worst_month.setdefault(d[:7], []).append(g)
        months = {k: round(float(np.median(v)), 1) for k, v in worst_month.items()
                  if np.median(v) > 2.0}
        flag = "FAIL" if months else "ok  "
        print(f"{flag} F.pkl          readings vs truth: median gap {np.median(gaps):.2f} mph, "
              f"{int((gaps > 3).sum())} of {len(gaps)} days over 3 mph")
        if months:
            bad += 1
            print(f"     months whose median gap exceeds 2 mph: {months}")
            print(f"     worst days: {off}")

    print()
    print("ALL TABLES AGREE WITH THE TRUTH FILES" if not bad else
          f"{bad} CHECK(S) FAILED — rebuild before measuring anything")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
