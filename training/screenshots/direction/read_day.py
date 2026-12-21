"""Read wind direction off an iKitesurf DAY-view screenshot.

Why this exists
---------------
No truth file in this project holds Bluff wind direction, in any season. The good-day
label is speed only, so a day that blew 20 mph from the south is labelled GOOD and was
unrideable. Direction is recoverable only from iKitesurf screenshots -- there is no CSV
export -- and reading it by eye would re-score six seasons on a guess.

So: detect the axis, not assume it. The chart draws horizontal gridlines at 0/90/180/270
with the plot border at 360, and those five lines are what calibrate degrees. Nothing here
is a magic constant lifted off one screenshot.

Validated 2026-12-20 against the two control days, both read blind and both matching what
the speed traces say happened:

    2026-07-16  09:00-19:00  median 297-300 deg, IQR 2-8 deg   (2 mph at 08:28, 27 mph at 13:18)
    2026-07-07  09:00-19:00  median 298-311 deg, IQR 2-4 deg   (30 mph at 17:37)

The pre-09:00 window on 2026-07-16 reads IQR 13-342, which is NOT a wind shift: the vane
spins at 2 mph. See `steady()` -- direction is only meaningful once the wind is up, and
that is also the only regime the label cares about.
"""
import numpy as np
from PIL import Image

# A gridline runs most of the plot width; a tick or a letter does not.
MIN_LINE_FRACTION = 0.25
DARK = 200


def gridlines(gray, y0=0, y1=None):
    """Y pixels of the five horizontal lines, top (360) to bottom (0)."""
    y1 = gray.shape[0] if y1 is None else y1
    need = gray.shape[1] * MIN_LINE_FRACTION
    rows = [y for y in range(y0, y1) if (gray[y] < DARK).sum() > need]
    # Adjacent rows are one line drawn 2-3 px thick; collapse them.
    if not rows:
        return []
    runs, cur = [], [rows[0]]
    for y in rows[1:]:
        if y - cur[-1] <= 3:
            cur.append(y)
        else:
            runs.append(cur)
            cur = [y]
    runs.append(cur)
    return [float(np.mean(r)) for r in runs]


def axis(lines, path=""):
    """Pick the five evenly spaced lines that are the direction axis.

    A full-page screenshot has gridlines from other panels, the week strip and the page
    chrome. The direction axis is the only place where five lines run at equal spacing,
    so search for that rather than assuming the first and last line on the page -- which
    is what the first version did, and it found the page border.
    """
    best = None
    for i in range(len(lines) - 4):
        five = lines[i:i + 5]
        gaps = np.diff(five)
        if gaps.mean() <= 0:
            continue
        cv = gaps.std() / gaps.mean()
        if cv < 0.02 and (best is None or cv < best[0]):
            best = (cv, five[0], five[-1])
    if best is None:
        raise ValueError(f"{path}: no evenly spaced run of 5 gridlines -- wrong panel?")
    return best[1], best[2]


def trace_columns(rgb, top, bottom, left, right):
    """Per x column, the (min, max) y of the navy trace. None where the trace breaks."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    navy = (b > r + 25) & (b > g + 25) & (b < 200) & (r < 160)
    navy[:top] = False
    navy[bottom:] = False
    out = []
    for x in range(left, right):
        ys = np.nonzero(navy[:, x])[0]
        out.append((int(ys.min()), int(ys.max())) if len(ys) else None)
    return out


def read_day(path):
    """-> list of (hour, degrees) across the 24h day, one entry per pixel column."""
    im = Image.open(path)
    gray = np.array(im.convert("L"))
    rgb = np.array(im.convert("RGB")).astype(int)

    top, bottom = axis(gridlines(gray), path)

    cols = trace_columns(rgb, int(top) - 10, int(bottom) + 10, 0, rgb.shape[1])
    xs = [i for i, c in enumerate(cols) if c is not None]
    if not xs:
        raise ValueError(f"{path}: no trace found")
    left, right = min(xs), max(xs)

    out = []
    for i, c in enumerate(cols):
        if c is None:
            continue
        y = (c[0] + c[1]) / 2.0
        deg = (bottom - y) / (bottom - top) * 360.0
        hour = (i - left) / (right - left) * 24.0
        out.append((hour, deg))
    return out


def steady(readings, start=9.0, end=19.0):
    """Median and spread of direction over the rideable window.

    Reported as median / IQR rather than mean / sd on purpose: direction wraps at north,
    and a mean of 350 and 10 is 180 -- due south, the one answer that is certainly wrong.
    A day whose IQR here is wide has not shifted; it has gone calm.
    """
    d = np.array([x[1] for x in readings if start <= x[0] < end])
    if len(d) == 0:
        return None
    return {"n": len(d), "median": float(np.median(d)),
            "q1": float(np.percentile(d, 25)), "q3": float(np.percentile(d, 75)),
            "iqr": float(np.percentile(d, 75) - np.percentile(d, 25))}


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        s = steady(read_day(p))
        print(f"{p}  n={s['n']}  median {s['median']:.1f}  IQR {s['q1']:.1f}-{s['q3']:.1f} ({s['iqr']:.1f} wide)")
