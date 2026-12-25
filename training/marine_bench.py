"""Does the human forecaster beat our evening model? (queue item 16a, the benchmark)

The Coastal Waters Forecast for the Waddell zone is written the evening before by Monterey
forecasters who account for coastal eddies by hand. WWF-NDF-2 is our trained evening model, issued
at the same time for the same day, and the scoreboard already names its claim as the one least
worth believing. So the human forecast is the strongest free external check this project has.

Judged exactly the way NDF-1 was replayed on 2026-12-22, so the comparison is like for like:
  * the human forecast is turned into a good/not-good call by a rule with ONE free parameter
    (the knot threshold), and that threshold is fitted LEAVE-ONE-YEAR-OUT -- training years only;
  * the same days, the same truth, the same scorer, reported side by side with NDF-2;
  * a direction gate, because Waddell needs NW: a 25 kt southerly is not a good day.

Second question, the user's own (2026-12-24): is it useful on the days the MODEL is unsure? That is
the watch_item.py question, and it gets watch_item.py's rule -- the undecided band is defined out of
fold, and a tell is only reported if it beats labels shuffled within year over the same search.

    python training/marine_bench.py --marine /tmp/dat/2026_marine.csv --truth /tmp/tr
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend")]

NW = ("WNW", "NW", "NNW", "N")          # Waddell's rideable quarter, as the zone text words it
NIGHT = ("NIGHT", "TONIGHT", "OVERNIGHT")


def tomorrow_period(g):
    """From one evening issuance, the period covering TOMORROW DAYTIME.

    Periods come in order: .TONIGHT..., then the next day by weekday name, then .<DAY> NIGHT...
    So tomorrow daytime is the first period that is not a night period. Derived from the ordering
    rather than from a hard-coded weekday list, and the chosen name is reported so a format drift
    across seasons shows up instead of silently picking the wrong day.
    """
    for _, r in g.iterrows():
        nm = str(r.period).upper()
        if not any(w in nm for w in NIGHT):
            return r
    return None


def to_calls(mar):
    """One row per forecast DAY: the evening-before call for that day."""
    mar = mar.copy()
    mar["date"] = pd.to_datetime(mar.date).dt.date
    rows = []
    for (d, pid), g in mar.groupby(["date", "product_id"], sort=True):
        r = tomorrow_period(g)
        if r is None:
            continue
        rows.append({"issued": d, "target": d + pd.Timedelta(days=1).to_pytimedelta(),
                     "product_id": pid, "period": r.period, "dir": r["dir"],
                     "kt_lo": pd.to_numeric(r.kt_lo, errors="coerce"),
                     "kt_hi": pd.to_numeric(r.kt_hi, errors="coerce"),
                     "gust": pd.to_numeric(r.gust_kt, errors="coerce"), "text": r.text})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # several issuances a day: keep the LAST one before midnight, which is what a rider would read
    out = out.sort_values(["target", "product_id"]).groupby("target", as_index=False).last()
    return out


def labels(truth_dir):
    """good/not-good per day, from the same truth files the model trains on."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "figures_truth", os.path.join(HERE, "..", "backend", "waddell", "truth.py"))
    rows = {}
    for fn in sorted(glob.glob(os.path.join(truth_dir, "ikitesurf_bluff_*.json"))):
        with open(fn) as f:
            rows.update(json.load(f))
    return rows


def score(pred_good, good, label):
    pred_good, good = np.asarray(pred_good, bool), np.asarray(good, bool)
    n = len(good)
    red_miss = float((~pred_good & good).sum() / max(good.sum(), 1))
    green_right = float((pred_good & good).sum() / max(pred_good.sum(), 1))
    return {"model": label, "days": n, "called_good": int(pred_good.sum()),
            "red_miss": red_miss, "green_right": green_right,
            "right": float((pred_good == good).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--marine", required=True, help="glob of exported marine CSVs")
    ap.add_argument("--truth", default="/tmp/tr")
    ap.add_argument("--min-minutes", type=int, default=120)
    a = ap.parse_args()

    files = sorted(glob.glob(a.marine))
    if not files:
        sys.exit(f"no marine CSVs matched {a.marine}")
    mar = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"{len(files)} file(s), {len(mar)} period rows")
    print("zone names:", mar.zone_name.dropna().unique()[:4])
    print("periods chosen per issuance will be reported below\n")

    calls = to_calls(mar)
    if calls.empty:
        sys.exit("no tomorrow-daytime periods found -- check the period wording")
    print(f"{len(calls)} forecast days, period names used: "
          f"{calls.period.value_counts().head(8).to_dict()}")
    print(f"direction parsed on {calls['dir'].ne('').mean() * 100:.1f}%, "
          f"knots on {calls.kt_hi.notna().mean() * 100:.1f}%")
    print(f"direction mix: {calls['dir'].value_counts().head(8).to_dict()}\n")
    calls.to_csv("/tmp/work/marine_calls.csv", index=False)
    print("-> /tmp/work/marine_calls.csv  (join to truth and score next)")


if __name__ == "__main__":
    main()
