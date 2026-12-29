"""Can the Ano Nuevo sensor (069PG) stand in for the Bluff as the page's big wind number? No (2026-12-29).

    python training/anonuevo_vs_bluff.py --csv waddell_morning_inputs_v2_2023_2026.csv --truth /tmp/truthbr

The CSV is the owner's download and is on no branch. It covers March-September 2023-26 and holds one hourly average (8:00-8:50)
and the strongest 1-5 PM gust. There are no winter readings and no afternoon averages, so winter south wind is untested.
"""
import argparse
import json

import numpy as np
import pandas as pd

RIDE = 16.7
SECTOR = {**dict.fromkeys(("WNW", "NW", "NNW"), "NW"), **dict.fromkeys(("SE", "SSE", "S", "SSW", "SW"), "S")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--truth", default="/tmp/truthbr"); a = ap.parse_args()
    T = {}
    for f in ("2021_2025", "2026"):
        T.update(json.load(open(f"{a.truth}/ikitesurf_bluff_{f}.json")))

    def mean(d, lo, hi):
        v = T.get(d) or {}
        if not v.get("mph"):
            return np.nan
        m = np.array([np.nan if x is None else x for x in v["mph"]], float)
        h = np.arange(len(m)) / len(m) * (v.get("span_h") or 24)
        s = m[(h >= lo) & (h < hi)]
        return np.nanmean(s) if np.isfinite(s).any() else np.nan
    c = pd.read_csv(a.csv)
    c["b8"], c["pm"] = [mean(d, 8, 8.9) for d in c.date], [mean(d, 13, 17) for d in c.date]
    c["an"], c["gust"] = c.anonuevo_wind_8am_mph, c.hindsight_anonuevo_gust_1to5pm_mph
    c["sector"] = c.anonuevo_dir_8am.map(SECTOR).fillna("other")
    o = c.dropna(subset=["an", "b8"])
    f = lambda g: pd.Series({"mornings": len(g), "typical_gap_mph": (g.an - g.b8).median(), "r": g.an.corr(g.b8), "bluff_rideable": (g.b8 >= RIDE).sum(),
                             "an_agrees": ((g.b8 >= RIDE) & (g.an >= RIDE)).sum()})
    print("8 AM, all\n", f(o).round(2).to_string()); print(o.groupby("sector")[["an", "b8"]].apply(f).round(2).to_string())
    print(o.groupby(pd.cut(o.b8, [-1, 5, 10, 14, RIDE, 20, 50]))[["an", "b8"]].apply(f).round(2).to_string())
    w = c[(c.pm >= RIDE) & c.gust.notna()]
    print(f"1-5 PM, {len(w)} windy afternoons: Bluff average {w.pm.median():.1f}, Ano Nuevo strongest gust {w.gust.median():.1f}, gust below that average on {(w.gust < w.pm).mean():.0%}")


if __name__ == "__main__":
    main()
