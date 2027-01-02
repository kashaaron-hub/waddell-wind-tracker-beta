"""ECMWF's AI model (AIFS), 12Z run as issued, 1 to 7 days out, read at the points the Week forecast uses. On file from March 2024.
    OMP_NUM_THREADS=1 python pull_aifs.py OUT.csv TABLE [first N runs]        (needs eccodes)"""
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import eccodes as ec
import pandas as pd

from pull import get
PT = dict(wad=(37.05, -122.38), bod=(38.3, -123.4), sur=(36.3, -122.1), sfo=(37.62, -122.4), sac=(38.5, -121.5), off=(38, -130), acv=(41, -124.1), mry=(36.6, -121.9))
F = [("10u", None), ("10v", None), ("msl", None), ("2t", None), ("u", "925"), ("v", "925"), ("t", "850")]


def one(a):
    d, k = a
    r, h = {"run": str(d)[:10], "k": k}, 12 + 24 * k
    try:
        for name in ("aifs-single", "aifs"):
            u = f"https://storage.googleapis.com/ecmwf-open-data/{d:%Y%m%d}/12z/{name}/0p25/oper/{d:%Y%m%d}120000-{h}h-oper-fc"; ix = get(u + ".index")
            if ix: break
        if not ix: return r
        rows = [json.loads(x) for x in ix.decode().strip().split("\n")]
        for n, lv in F:
            x = next((x for x in rows if x["param"] == n and x.get("levelist") == lv), None)
            if x is None: continue
            g = ec.codes_new_from_message(get(u + ".grib2", f"bytes={x['_offset']}-{x['_offset'] + x['_length'] - 1}")); v = ec.codes_get_values(g).reshape(-1, 1440); left = ec.codes_get(g, "longitudeOfFirstGridPointInDegrees"); ec.codes_release(g)
            for p, (la, lo) in PT.items(): r[f"{n}{lv or ''}_{p}"] = round(float(v[round((90 - la) / .25), round(((lo - left) % 360) / .25) % 1440]), 3)
    except Exception as e: print(d, k, type(e).__name__, str(e)[:100], file=sys.stderr)
    return r


def chunk(c):
    with ThreadPoolExecutor(12) as ex: return list(ex.map(one, c))


if __name__ == "__main__":
    t = pd.read_pickle(sys.argv[2]); J = sorted({(pd.Timestamp(r), k) for r, k in zip(t.run, t.k) if str(r) >= "2024-03-01"}); J = J[:int(sys.argv[3]) * 7] if len(sys.argv) > 3 else J; z = time.time()
    with ProcessPoolExecutor(4) as ex: R = [r for c in ex.map(chunk, [J[i::64] for i in range(64)]) for r in c]
    with open(sys.argv[1], "w", newline="") as f: w = csv.DictWriter(f, ["run", "k"] + [f"{n}{lv or ''}_{p}" for n, lv in F for p in PT]); w.writeheader(); w.writerows(sorted(R, key=lambda r: (r["run"], r["k"])))
    print(len(R), "rows,", sum("10u_wad" in r for r in R), "filled,", round(time.time() - z), "s")
