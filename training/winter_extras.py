"""Queue item 3a: do marine-layer depth, sunlight and visibility help the WINTER model?

They were shipped into the 9am summer model and NDF-2 on 2026-12-22 (decided 87 -> 90% and
79 -> 82%). The winter exports did not exist then. They do now (11 tags, 2026-12-23), so this
runs the same candidate through the winter model's own held-out scorer -- whole winters out,
cutoffs nested inside the training winters -- for both the evening call and the 9am call.

Four-step rule: this is step 1, plus the column-matched null (step 2) via --null. The extras
are 7 columns, so the null draws 7.

    python training/winter_extras.py --dat /tmp/dat2 --null 12
"""
import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend")]
import winter as W                                     # noqa: E402
from input_value_map import ll                         # noqa: E402
from waddell import ndf2 as ND                         # noqa: E402


def extras(kind, files):
    """ndf2.extra_block per day, from the _x exports -- the same builder the live model uses."""
    keys = sorted({k for k, _ in ND.EXTRA.values()})
    pts = {p for _, ps in ND.EXTRA.values() for p in ps}
    rows = []
    for fn in files:
        x = pd.read_csv(fn)
        x = x[(x.kind == kind) & (x.point.isin(pts))]
        for d, y in x.groupby("date"):
            E = {(r.valid_pt, r.point): {k: getattr(r, k) for k in keys} for r in y.itertuples()}
            rows.append({"date": d, **{"x_" + k: v for k, v in ND.extra_block(E).items()}})
    return pd.DataFrame(rows).drop_duplicates("date")


def figures(st, y, p, m):
    st, yy, q = st[m], y[m], p[m]
    gr, yl = st == "green", st == "orange"
    return {"red_miss": float((st[yy == 1] == "red").mean()), "greens": int(gr.sum()),
            "green_right": float(yy[gr].mean()) if gr.any() else float("nan"),
            "yellow": float(yl.mean()), "log_loss": float(ll(q, yy).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dat", default="/tmp/dat2")
    ap.add_argument("--null", type=int, default=12, help="seeds for the column-matched null")
    a = ap.parse_args()
    for kind in ("eve", "run9"):
        t, cols, s = W.data(kind)
        x = extras(kind, [f"{a.dat}/{tg}_hrrr_x.csv" for tg in W.TAGS])
        xc = [c for c in x.columns if c != "date"]
        t2 = t.merge(x, on="date", how="left").reset_index(drop=True)
        assert len(t2) == len(t), "extras duplicated days"
        cov = t2[xc].notna().mean().min()
        y, c = t2.good.values.astype(int), t2.core.values
        print(f"\n== {kind}: {len(t2)} days, {int(c.sum())} in winter mode with {int(y[c].sum())} good "
              f"| {len(cols)} inputs + {len(xc)} extras (coverage {cov:.3f})", flush=True)

        p0, st0 = W.heldout(t2, cols)
        f0 = figures(st0, y, p0, c)
        print("  base    ", {k: round(v, 4) for k, v in f0.items()}, flush=True)
        p1, st1 = W.heldout(t2, cols + xc)
        f1 = figures(st1, y, p1, c)
        print("  + extras", {k: round(v, 4) for k, v in f1.items()}, flush=True)

        if a.null:
            rng = np.random.default_rng(7)
            rows = []
            for i in range(a.null):
                t3 = t2.copy()
                nc = [f"null{i}_{j}" for j in range(len(xc))]
                for n in nc:
                    t3[n] = rng.normal(size=len(t3))
                pn, stn = W.heldout(t3, cols + nc)
                rows.append(figures(stn, y, pn, c))
                print(f"    null seed {i}: ll {rows[-1]['log_loss']:.4f} "
                      f"red_miss {rows[-1]['red_miss']:.4f} green_right {rows[-1]['green_right']:.4f}", flush=True)
            n = pd.DataFrame(rows)
            print(f"  null ({a.null} seeds, {len(xc)} random cols):")
            for k in ("red_miss", "green_right", "yellow", "log_loss"):
                lo, hi, mu, sd = n[k].min(), n[k].max(), n[k].mean(), n[k].std()
                z = (f1[k] - mu) / sd if sd else float("nan")
                print(f"    {k:12s} null {lo:.4f}-{hi:.4f} (mean {mu:.4f}) | base {f0[k]:.4f} "
                      f"| candidate {f1[k]:.4f} | z {z:+.2f}")


if __name__ == "__main__":
    main()
