"""Perturbation test for the evening model (the test that killed Froude).

The evening result rests on one claim: the day-before 00Z HRRR run carries the skill. Inside that
block two choices are arbitrary -- which valid times get averaged (13:00-16:00) and which of the 13
grid points go in. If the gain belongs to the forecast run it survives moving them; if it belongs to
an arbitrary constant it moves with the constant, as Froude's 0.5-1.0 band did.

The observation block (y_*) and prev_good are reused unchanged from the base table, so exactly one
thing differs between runs.

    python training/eve_perturb.py
"""
import os, sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "summer_model"), os.path.join(HERE, "..", "backend")]
from scoreboard import base_features, loyo, loyo_cutoffs, score  # noqa: E402
import eve_table as ET  # noqa: E402
from waddell import ndf2 as ND  # noqa: E402

ALL_PTS = ["anonuevo_off", "b46012", "b46026", "b46042", "hmb", "modesto", "ridge", "sac",
           "salinas", "sfo", "sjc", "waddell", "waddell_off"]
OFFSHORE = ["anonuevo_off", "b46012", "b46026", "b46042", "hmb", "waddell_off"]

VARIANTS = {
    "base (13-16, all 13 points)":   dict(vts=("13:00", "14:00", "15:00", "16:00"), pts=ALL_PTS),
    "window 14-15 only":             dict(vts=("14:00", "15:00"), pts=ALL_PTS),
    "window 15-16 only":             dict(vts=("15:00", "16:00"), pts=ALL_PTS),
    "waddell_off point removed":     dict(vts=("13:00", "14:00", "15:00", "16:00"),
                                          pts=[p for p in ALL_PTS if p != "waddell_off"]),
    "offshore/coastal points only":  dict(vts=("13:00", "14:00", "15:00", "16:00"), pts=OFFSHORE),
}


def eve_block(vts, pts):
    """Rebuild just the e_* columns under one set of arbitrary choices."""
    ND.VTS = tuple(vts)
    rows = []
    for y in range(2021, 2027):
        E = ET.eve_rows(y)
        for dk, cells in E.items():
            keep = {(k[1], k[2]): v for k, v in cells.items() if k[2] in pts}
            if not keep:
                continue
            f = ND.eve_block(keep)
            f["date"] = dk
            rows.append(f)
    return pd.DataFrame(rows)


def main():
    base = pd.read_pickle("/tmp/ml/eve.pkl")
    keep = [c for c in base.columns if not c.startswith("e_")]
    obs = base[keep]
    good = base.good.values.astype(int)
    print(f"{len(base)} days; observation block and prev_good held fixed\n", flush=True)
    out = []
    for nm, kw in VARIANTS.items():
        blk = eve_block(kw["vts"], kw["pts"])
        df = obs.merge(blk, on="date", how="left")
        assert len(df) == len(base), (len(df), len(base))
        cols = base_features(df) + ["prev_good"]
        pr = loyo(df, cols)
        th = loyo_cutoffs(df, cols, 0.06, 0.94)
        s = score(pr, good, th, np.ones(len(df), bool))
        s.update({"variant": nm, "cols": len(cols), "log_loss": log_loss(good, pr)})
        out.append(s)
        print(f"{nm:32s} n={len(cols):4d}  red_miss {s['red_miss']:.3f}  green_right "
              f"{s['green_right']:.3f}  decided {s['decided']:.3f}  log loss {s['log_loss']:.3f}",
              flush=True)
    t = pd.DataFrame(out)
    print("\nspread across variants:")
    for c in ("red_miss", "green_right", "decided", "log_loss"):
        print(f"  {c:12s} {t[c].min():.3f} - {t[c].max():.3f}   (range {t[c].max()-t[c].min():.3f})")


if __name__ == "__main__":
    main()
