"""Test new HRRR inputs one group at a time, on the 9am model and on NDF-2.

Screen on log loss (6 fits) against a COLUMN-MATCHED null of random columns, then score survivors in
full. Column lists were fixed before any result was seen. 9am groups read the lag2 files only (the
7am run, which is what is out at 9:15); the lag0 9am run is not published in time and would leak.

    python training/wx_groups.py --model 9am --groups fcst13 --seeds 24
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend")]
from scoreboard import BAND, NOT_LIVE, base_features, check_live_inputs, loyo, loyo_cutoffs, score, day_types  # noqa: E402
from input_value_map import ll  # noqa: E402
from waddell import ndf2 as ND  # noqa: E402

# group -> [(column, field, points averaged, hours: mean over 13-16)]
GROUPS = {
    "pbl":    [("pbl_off", "pbl_ft", ["waddell_off"]), ("pbl_coast", "pbl_ft", ["waddell", "hmb"]), ("pbl_inland", "pbl_ft", ["sjc", "salinas"])],
    "cloud":  [("cl_off", "cloud_low", ["waddell_off", "b46012"]), ("cl_coast", "cloud_low", ["waddell", "hmb"]), ("ct_inland", "cloud_tot", ["sjc", "sac", "modesto"])],
    "humid":  [("rh_off", "rh_pct", ["waddell_off"]), ("dp_inland", "dewp_f", ["sac", "modesto", "sjc", "salinas"])],
    "gust":   [("gu_off", "gust_kt", ["waddell_off"]), ("gu_beach", "gust_kt", ["waddell"])],
    "vis":    [("vi_off", "vis_mi", ["waddell_off", "b46012"]), ("vi_coast", "vis_mi", ["waddell", "hmb"])],
    "solar":  [("so_coast", "solar_wm2", ["waddell", "hmb"]), ("so_inland", "solar_wm2", ["sac", "modesto", "sjc"])],
    "psfc":   [("ps_off_sac", "psfc_mb", None)],          # offshore minus Sacramento
    "precip": [("pr_all", "prate_mmhr", ["waddell", "waddell_off", "sfo"])],
}


def load(dirpath, suffix, kind):
    fs = [f"{dirpath}/{y}{suffix}.csv" for y in range(2021, 2027)]
    miss = [f for f in fs if not os.path.exists(f)]
    if miss: raise SystemExit(f"missing exports: {miss}")
    return pd.concat([pd.read_csv(f).query("kind == @kind") for f in fs], ignore_index=True)


def group_cols(raw, group):
    out = {}
    for name, field, pts in GROUPS[group]:
        if pts is None:
            w = raw.pivot_table(index="date", columns="point", values=field, aggfunc="mean"); out[name] = w["waddell_off"] - w["sac"]
        else:
            out[name] = raw[raw.point.isin(pts)].groupby("date")[field].mean()
    return pd.DataFrame(out).reset_index()


def fcst13(raw):
    """NDF-2's own feature block, from the morning run's 1-4pm forecast."""
    rows = []
    for d, x in raw.groupby("date"):
        E = {(r.valid_pt, r.point): {k: (None if pd.isna(getattr(r, k)) else getattr(r, k)) for k in ("spd_kt", "dir_deg", "mslp_mb", "t_f")} for r in x.itertuples()}
        rows.append({"date": d, **{"m" + k: v for k, v in ND.eve_block(E).items()}})
    return pd.DataFrame(rows)


def extra_frame(raw, prefix):
    """Every extra column, through the live builder (ndf2.extra_block)."""
    keys = sorted({k for k, _ in ND.EXTRA.values()}); pts = {p for _, ps in ND.EXTRA.values() for p in ps}
    rows = []
    for d, x in raw[raw.point.isin(pts)].groupby("date"):
        E = {(r.valid_pt, r.point): {k: getattr(r, k) for k in keys} for r in x.itertuples()}
        rows.append({"date": d, **{prefix + k: v for k, v in ND.extra_block(E).items()}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["9am", "ndf2"]); ap.add_argument("--groups"); ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--x", default="/tmp/datx"); ap.add_argument("--dat", default="/tmp/dat"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--ledger", default="training/input_ledger.csv")
    a = ap.parse_args()
    if a.model == "9am":
        df = pd.read_pickle("/tmp/ml/f9_live.pkl"); df = df[pd.to_datetime(df.date).dt.month.between(4, 9)].reset_index(drop=True)
        cols = base_features(df, exclude=NOT_LIVE + BAND); check_live_inputs(cols, strict=True); src, kind = "lag2_hrrr", "run9"
    else:
        df = pd.read_pickle("/tmp/ml/eve.pkl").reset_index(drop=True); cols = ND._bundle()["variants"]["hrrr"]["columns"]; src, kind = "_hrrr", "eve"
    df["date"] = df.date.astype(str); g = df.good.values.astype(int); yrs = df.year.values; m = np.ones(len(df), bool)
    b = ll(loyo(df, cols), g); print(f"{a.model}: {len(df)} days, {len(cols)} inputs, log loss {b.mean():.4f}", flush=True)
    nulls = {}
    def null(k):
        if k not in nulls:
            r = []
            for s in range(a.seeds):
                rng = np.random.default_rng(1000 + s); t = pd.concat([df, pd.DataFrame({f"rnd{i}": rng.normal(size=len(df)) for i in range(k)})], axis=1)
                r.append(ll(loyo(t, cols + [f"rnd{i}" for i in range(k)]), g).mean())
            nulls[k] = np.array(r)
        return nulls[k]
    led = []
    for name in a.groups.split(","):
        blk = fcst13(load(a.dat, src, kind)) if name == "fcst13" else group_cols(load(a.x, src + "_x", kind), name)
        new = [c for c in blk.columns if c != "date"]; t = df.merge(blk, on="date", how="left"); assert len(t) == len(df)
        p = loyo(t, cols + new); l = ll(p, g); n = null(len(new))
        better = [int(l[yrs == y].mean() < b[yrs == y].mean()) for y in np.unique(yrs)]
        print(f"{name:7s} +{len(new):2d} cols cover {t[new[0]].notna().mean():.2f}  ll {l.mean():.4f}  null {n.mean():.4f} [{n.min():.4f}-{n.max():.4f}]  z {(l.mean()-n.mean())/n.std(ddof=1):+.2f}  years better {sum(better)}/6", flush=True)
        for c, mk in {"overall": m, **day_types(df), **{f"year {y}": yrs == y for y in np.unique(yrs)}}.items():
            led.append({"model": a.model, "group": name, "n_cols": len(new), "cond": c, "days": int(mk.sum()), "ll_old": b[mk].mean(), "ll_new": l[mk].mean(), "null_mean": n.mean(), "null_min": n.min()})
        if a.full:
            for lab, tt, cc in (("old", df, cols), ("new", t, cols + new)):
                print("   ", lab, {k: round(float(v), 4) for k, v in score(loyo(tt, cc), g, loyo_cutoffs(tt, cc, .06, .94), m).items()}, flush=True)
    pd.DataFrame(led).to_csv(a.ledger, mode="a", header=not os.path.exists(a.ledger), index=False)


if __name__ == "__main__":
    main()
