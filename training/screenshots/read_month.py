"""SUPERSEDED 2026-12-15 -- do not file truth from this. See week_strip/README.md.

Three faults: it treats each box as one day (each row is one continuous week, and boxes drift by
hours in a narrow window); it assumes gridlines every 10 mph (some rows are every 20, read at
half); and find_grid drops the top row on some captures, shifting every date a week.

Read a Waddell Bluff month view from iKitesurf: average, gust and lull per cell.

Supersedes read_ik2.py for new captures. Two changes that matter:
  * the grid is found automatically, so a screenshot at any window size or zoom works
    (read_ik2.py had the crop hard-coded to one batch and silently failed otherwise);
  * dates come from the month, not a hand-kept file-id map — the iKitesurf grid always
    starts on the Sunday on or before the 1st.

The gust and lull lines were always extractable; read_ik2.py already emitted them. Only
112 of ~1,100 stored days carry them because it was run over seven month views.

    python training/screenshots/read_month.py --month 2026-09 shot.png [more.png ...] --out ik.json
"""
import argparse
import json
from datetime import date, timedelta

import numpy as np
from PIL import Image

CELL_BG = 237          # light grey cell background
MIN_CELL_W, MIN_CELL_H = 90, 40


def runs(mask, min_len):
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def masks(g):
    R, G, B = g[..., 0], g[..., 1], g[..., 2]
    bg = (abs(R - CELL_BG) <= 2) & (abs(G - CELL_BG) <= 2) & (abs(B - CELL_BG) <= 2)
    fill = (B >= 240) & (R >= 200) & (R <= 222) & (abs(R - G) <= 3)      # lavender area fill
    return bg, fill


def _wide_runs(row, min_len):
    n, s = 0, None
    for i, v in enumerate(list(row) + [False]):
        if v and s is None:
            s = i
        if not v and s is not None:
            if i - s >= min_len:
                n += 1
            s = None
    return n


def find_grid(a, step=2):
    """Bounding box of the month grid.

    The grid's signature is a band of rows each crossed by five to eight wide runs of
    cell background — seven day cells side by side. Nothing else on a desktop screenshot
    looks like that, so this survives the browser chrome, the detail chart below and any
    window size.
    """
    bg, fill = masks(a)
    cell = bg | fill
    ys = np.arange(0, a.shape[0], step)
    cnt = np.array([_wide_runs(cell[y], MIN_CELL_W) for y in ys])
    good = ys[(cnt >= 5) & (cnt <= 8)]
    if len(good) < 10:
        return None
    segs = np.split(good, np.where(np.diff(good) > 25 * step)[0] + 1)
    segs = [s for s in segs if len(s) * step >= 60]
    if not segs:
        return None
    y0, y1 = segs[0].min(), segs[-1].max() + step
    band = cell[y0:y1]
    cols = runs(band.mean(axis=0) > 0.25, MIN_CELL_W)
    if not cols:
        return None
    return int(y0), int(y1), int(cols[0][0]), int(cols[-1][1])


def first_sunday(month):
    y, m = (int(x) for x in month.split("-"))
    d = date(y, m, 1)
    return d - timedelta(days=(d.weekday() + 1) % 7)       # Sunday on or before the 1st


def trace(mask, width, zero, sp):
    out = []
    for x in range(width):
        ys = np.where(mask[:, x])[0]
        out.append(None if not len(ys) else round(float((zero - (ys.min() + 1.0)) / sp * 10), 1))
    return out


def read(path, first, bounds=None):
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    box = bounds or find_grid(a)
    if box is None:
        return {}, "no grid found"
    y0, y1, x0, x1 = box
    g = a[y0:y1, x0:x1]
    bg, fill = masks(g)
    white = (g[..., 0] >= 250) & (g[..., 1] >= 250) & (g[..., 2] >= 250)
    cols = [c for c in runs((bg | fill).mean(axis=0) > 0.25, MIN_CELL_W) if c[1] - c[0] >= 100]
    rows = [r for r in runs((~white).mean(axis=1) > 0.6, MIN_CELL_H) if r[1] - r[0] >= 50]
    res = {}
    for ri, (ra, rb) in enumerate(rows):
        for ci, (ca, cb) in enumerate(cols):
            d = first + timedelta(days=ri * 7 + ci)
            sub, f = g[ra:rb, ca:cb], fill[ra:rb, ca:cb]
            if f.sum() < 50:
                res[str(d)] = {"calm": True, "mph": None}
                continue
            grey = ((abs(sub[..., 0] - sub[..., 1]) <= 2) & (sub[..., 0] >= 220)
                    & (sub[..., 0] <= 234) & (abs(sub[..., 2] - sub[..., 0]) <= 2))
            frac = grey.sum(axis=1) / np.maximum(1, (~f).sum(axis=1))
            ly = []
            for y in [y for y in range(len(frac)) if frac[y] > 0.3]:
                if not ly or y - ly[-1][-1] > 2:
                    ly.append([y])
                else:
                    ly[-1].append(y)
            ly = [sum(v) / len(v) for v in ly]
            base = max(np.where(f.any(axis=1))[0])
            if len(ly) >= 2:
                sp = float(np.median(np.diff(sorted(ly))))
                zero = max(ly)
                while zero < base - 3:
                    zero += sp
            else:
                continue                                   # no scale: unreadable cell
            W = cb - ca
            navy = ((sub[..., 2] - sub[..., 0]) >= 40) & (sub[..., 0] <= 130) & (abs(sub[..., 0] - sub[..., 1]) <= 8)
            red = (sub[..., 0] >= 200) & (sub[..., 1] <= 110) & (sub[..., 2] <= 110)
            grn = ((sub[..., 1] >= 145) & (sub[..., 1] <= 195) & (sub[..., 0] >= 95)
                   & (sub[..., 0] <= 165) & (sub[..., 2] <= 125) & (sub[..., 1] - sub[..., 0] >= 15))
            avg = []
            for x in range(W):
                ys = np.where(navy[:, x])[0]
                if len(ys):
                    avg.append(round(float((zero - (ys.min() + 1.5)) / sp * 10), 1))
                else:
                    fy = np.where(f[:, x])[0]
                    avg.append(round(float((zero - fy.min()) / sp * 10), 1) if len(fy) else 0.0)
            res[str(d)] = {"mph": avg, "gust": trace(red, W, zero, sp), "lull": trace(grn, W, zero, sp),
                           "spacing": sp, "w": W, "span_h": 24.0, "src": "read_month"}
    return res, f"grid {y1-y0}x{x1-x0}px, {len(rows)} rows x {len(cols)} cols"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", required=True, help="YYYY-MM of the month view")
    ap.add_argument("--out", default="")
    ap.add_argument("--bounds", default="", help="y0,y1,x0,x1 override if auto-detection misses")
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    first = first_sunday(a.month)
    out = {}
    for p in a.images:
        bb = tuple(int(v) for v in a.bounds.split(",")) if a.bounds else None
        res, note = read(p, first, bb)
        got = [k for k, v in res.items() if v.get("mph")]
        withgl = [k for k, v in res.items() if v.get("gust")]
        print(f"{p}: {note} · {len(got)} days read, {len(withgl)} with gust/lull")
        out.update(res)
    if a.out:
        json.dump(out, open(a.out, "w"))
        print("wrote", a.out, len(out), "days")


if __name__ == "__main__":
    main()
