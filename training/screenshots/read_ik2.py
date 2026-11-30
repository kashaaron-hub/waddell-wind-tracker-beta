"""Measure iKitesurf Waddell Bluff month thumbnails: avg wind (blue line = top of lavender fill) per column."""
COLMIN = 250
BOUNDS = (515, 1225, 478, 2830)
import sys, json
import numpy as np
from PIL import Image
from datetime import date, timedelta

FILES = {  # file id: first date in grid (Sunday-start)
    "c4796cea": date(2026, 3, 1), "a6142426": date(2026, 3, 29), "8b1013d7": date(2026, 4, 26),
    "d34dbb6a": date(2026, 5, 31), "6979a293": date(2026, 6, 28), "2f5d8087": date(2026, 7, 26),
    "c4e21995": date(2026, 8, 30)}

def runs(mask, min_len):
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None: start = i
        if not v and start is not None:
            if i - start >= min_len: out.append((start, i))
            start = None
    return out

def analyse(fid, first):
    a = np.asarray(Image.open(f"/mnt/user-data/uploads/{fid}-image.png").convert("RGB")).astype(int)
    y0, y1, x0, x1 = BOUNDS
    g = a[y0:y1, x0:x1]
    R, G, B = g[..., 0], g[..., 1], g[..., 2]
    bg = (abs(R - 237) <= 2) & (abs(G - 237) <= 2) & (abs(B - 237) <= 2)
    fill = (B >= 240) & (R >= 200) & (R <= 222) & (abs(R - G) <= 3)
    white = (R >= 250) & (G >= 250) & (B >= 250)
    cellish = ~white
    cols = runs((bg | fill).mean(axis=0) > 0.25, 100)
    rows = [r for r in runs(cellish.mean(axis=1) > 0.6, 40) if r[1] - r[0] >= 90]
    cols = [c for c in cols if c[1] - c[0] >= COLMIN]
    res = {}
    for ri, (ra, rb) in enumerate(rows):
        for ci, (ca, cb) in enumerate(cols):
            d = first + timedelta(days=ri * 7 + ci)
            sub = g[ra:rb, ca:cb]; f = fill[ra:rb, ca:cb]; b = bg[ra:rb, ca:cb]
            if f.sum() < 50:                       # selected (yellow) / missing cell
                res[str(d)] = None if (ri == 0 and ci == 0) else {"calm": True, "mph": None}; continue
            # gridlines: rows where many pixels are slightly darker gray (220-234) and not fill/bg
            gr = ((abs(sub[..., 0] - sub[..., 1]) <= 2) & (sub[..., 0] >= 220) & (sub[..., 0] <= 234)
                  & (abs(sub[..., 2] - sub[..., 0]) <= 2))
            # count gridline-or-fill-at-line? use rows where gray line spans >30% of non-fill width
            frac = gr.sum(axis=1) / np.maximum(1, (~f).sum(axis=1))
            lines = [y for y in range(len(frac)) if frac[y] > 0.3]
            # collapse adjacent
            ly = []
            for y in lines:
                if not ly or y - ly[-1][-1] > 2: ly.append([y])
                else: ly[-1].append(y)
            ly = [sum(v) / len(v) for v in ly]
            base = max(np.where(f.any(axis=1))[0])  # lowest fill row ≈ zero line
            if len(ly) >= 2:
                sp = np.median(np.diff(sorted(ly)))
                zero = max(ly)
                while zero < base - 3:            # gridlines under the fill aren't visible: step down to the plot floor
                    zero += sp
            else:
                sp, zero = None, base
            navy = ((sub[..., 2] - sub[..., 0]) >= 40) & (sub[..., 0] <= 130) & (abs(sub[..., 0] - sub[..., 1]) <= 8)
            tops = []
            W = cb - ca
            for x in range(W):
                ys = np.where(navy[:, x])[0]
                if len(ys):
                    tops.append(zero - (ys.min() + 1.5))
                else:
                    fy = np.where(f[:, x])[0]
                    tops.append(zero - fy.min() if len(fy) else 0)
            tops = np.array(tops, float)
            red = (sub[..., 0] >= 200) & (sub[..., 1] <= 110) & (sub[..., 2] <= 110)
            grn = (sub[..., 1] >= 145) & (sub[..., 1] <= 195) & (sub[..., 0] >= 95) & (sub[..., 0] <= 165) & (sub[..., 2] <= 125) & (sub[..., 1] - sub[..., 0] >= 15)
            def line(mask):
                o = []
                for x in range(W):
                    ys = np.where(mask[:, x])[0]
                    o.append(zero - (ys.min() + 1.0) if len(ys) else np.nan)
                return np.array(o, float)
            gt, lt = line(red), line(grn)
            mph = tops / sp * 10 if sp else None
            res[str(d)] = {"spacing": float(sp) if sp else None, "lines": [round(v) for v in ly], "base": int(base),
                           "w": W, "mph": [round(float(v), 1) for v in mph] if mph is not None else None,
                           "gust": [None if np.isnan(v) else round(float(v) / sp * 10, 1) for v in gt] if sp else None,
                           "lull": [None if np.isnan(v) else round(float(v) / sp * 10, 1) for v in lt] if sp else None,
                           "tops": None if mph is not None else [round(float(v), 1) for v in tops]}
    return res, rows, cols

if __name__ == "__main__":
    out = {}
    for fid, first in FILES.items():
        res, rows, cols = analyse(fid, first)
        print(fid, first, "rows", len(rows), "cols", len(cols), [r[1]-r[0] for r in rows])
        for k, v in res.items():
            if v is None: continue
            if k not in out or out[k] is None: out[k] = v
    json.dump(out, open("/tmp/ik/ik.json", "w"))
    print(len(out), "days")
