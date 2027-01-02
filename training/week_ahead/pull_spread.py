"""How much the GEFS members disagree (standard deviation between them), 12Z run, 1 to 7 days out, at Waddell and Bodega.
    OMP_NUM_THREADS=1 python pull_spread.py OUT.csv TABLE [first N runs]      (needs eccodes; about 40,000 small reads)"""
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import eccodes as ec
import pandas as pd

from pull import get
F = {"UGRD:10 m above ground": "u", "VGRD:10 m above ground": "v", "PRMSL:mean sea level": "p"}
PT = {"wad": (37.05, -122.38), "bod": (38.3, -123.4)}


def one(a):
    d, k = a
    u = f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d:%Y%m%d}/12/atmos/pgrb2ap5/gespr.t12z.pgrb2a.0p50.f{9 + 24 * k:03d}"; r = {"run": str(d)[:10], "k": k}
    try:
        L = [x.split(":") for x in (get(u + ".idx") or b"").decode().strip().split("\n")]
        for j, x in enumerate(L):
            n = F.get(":".join(x[3:5]))
            if n:
                g = ec.codes_new_from_message(get(u, f"bytes={x[1]}-{int(L[j + 1][1]) - 1 if j + 1 < len(L) else ''}")); v = ec.codes_get_values(g).reshape(-1, 720); ec.codes_release(g)
                for p, (la, lo) in PT.items(): r[f"{n}_{p}"] = round(float(v[round((90 - la) / .5), round((lo + 360) / .5)]), 3)
    except Exception as e: print(u[-60:], type(e).__name__, e, file=sys.stderr)
    return r


def chunk(c):
    with ThreadPoolExecutor(32) as ex: return list(ex.map(one, c))


if __name__ == "__main__":
    t = pd.read_pickle(sys.argv[2]); J = sorted({(pd.Timestamp(r), k) for r, k in zip(t.run, t.k)}); J = J[:int(sys.argv[3]) * 7] if len(sys.argv) > 3 else J; z = time.time()
    with ProcessPoolExecutor(4) as ex: R = [r for c in ex.map(chunk, [J[i::64] for i in range(64)]) for r in c]
    with open(sys.argv[1], "w", newline="") as f: w = csv.DictWriter(f, ["run", "k"] + [f"{n}_{p}" for n in "uvp" for p in PT]); w.writeheader(); w.writerows(sorted(R, key=lambda r: (r["run"], r["k"])))
    print(len(R), "rows,", sum("u_wad" in r for r in R), "filled,", round(time.time() - z), "s")
