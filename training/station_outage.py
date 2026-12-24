"""Queue item 10b step 2, remaining cases: one STATION, one BUOY or the FOG GRID dies on its own.

The input value map (2026-12-22) blanked whole groups -- all five coastal stations at once, all
three buoys, the whole fog grid. That is not how an outage arrives. A single ASOS goes down, or
one buoy's mooring parts, and the other members of its group keep reporting, so the group-level
number says nothing about whether the model notices. The beach HRRR gridpoint (2026-12-23) is the
reason this matters: blanking all of HRRR looked survivable, but losing ONE of its 13 points
silently called 79 bad days green.

Shipped arrangement, exactly as `partial_outage.py` and `beach_point_standin.py`:
  * the model is trained on CLEAN data, whole years held out;
  * the cutoffs are the clean nested ones, because at deploy time the lines are already drawn;
  * the missing values are fed at PREDICT time only.
The figure that decides is not log loss. It is `green_on_bad` -- bad days called green -- because
that is the failure that reaches a rider, and the one nothing in the stack currently notices.

Caveat, deliberately not papered over: only columns NAMED for the source are blanked. `grad*` and
`dwp_valley` are built from several stations, and a real ASOS outage would also shift those. The
dewpoint half of that was measured on 2026-12-23 (harmless: 0-1 calls, no green/red flip); the
gradient half is listed per source below as `shared` and is NOT simulated here.

    python training/station_outage.py --table /tmp/ml/f9_live.pkl --out /tmp/work/station_outage.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "backend")]
import scoreboard as S      # noqa: E402
import partial_outage as PO  # noqa: E402

ASOS = ("KHAF", "KMRY", "KSFO", "KOAK", "KSQL", "KSAC", "KLVK", "KSJC", "KMOD", "KSNS")
BUOYS = ("46012", "46042", "46026")
# Columns whose NAME does not carry the station but whose VALUE depends on it.
SHARED = {"KSAC": ["sac_t", "sac_sfo_dt", "sac_tmax_yday", "grad*"], "KSFO": ["sac_sfo_dt", "grad*"],
          "KHAF": ["lvk_haf_dt", "fp_nw", "grad*"], "KLVK": ["lvk_haf_dt", "dwp_valley"],
          "KSJC": ["dwp_valley"], "KMOD": ["dwp_valley"], "KSNS": ["dwp_valley"], "KMRY": ["grad*"]}


def owned(cols, src):
    """Columns named for this source. sac_* are KSAC's; the rest go by prefix."""
    out = [c for c in cols if c.split("_")[0] == src]
    if src == "KSAC":
        out += [c for c in cols if c.startswith("sac_")]
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="/tmp/ml/f9_live.pkl")
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--out", default="")
    ap.add_argument("--null", type=int, default=0,
                    help="seeds for a column-matched control: blank N random inputs instead of a "
                         "real source, so the residual movement has a spread to be judged against")
    ap.add_argument("--null-cols", type=int, default=3)
    a = ap.parse_args()

    df = pd.read_pickle(a.table)
    lo, hi = map(int, a.months.split("-"))
    df = df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)
    cols = S.base_features(df, exclude=S.NOT_LIVE + S.BAND)
    S.check_live_inputs(cols, strict=True)
    good = df.good.values.astype(int)
    print(f"{len(df)} days, {good.sum()} good, {len(cols)} inputs")

    sources = {s: owned(cols, s) for s in ASOS + BUOYS}
    sources["fog grid (all)"] = [c for c in cols if c.startswith(("fog_", "g9_", "g7_"))]
    sources["fog grid (near only)"] = [c for c in cols if c.startswith("g9_") or c.startswith("g7_")]
    sources = {k: v for k, v in sources.items() if v}

    # Clean cutoffs and clean calls, once. Every outage arm reuses them: live, the lines are drawn
    # before the outage happens, and re-deriving them under the outage is what hides the damage.
    th = S.loyo_cutoffs(df, cols, a.miss, a.green)
    red, grn = th
    base_pr = PO.heldout_degraded(df, cols)
    base_st = np.where(base_pr < red, "red", np.where(base_pr >= grn, "green", "orange"))
    f0 = PO.figures(base_pr, good, th)
    print(f"cutoffs red<{np.mean(red):.3f} green>={np.mean(grn):.3f} (per-day means) | base ll {f0['log_loss']:.4f} "
          f"red_miss {f0['red_miss']:.4f} green_right {f0['green_right']:.4f} decided {f0['decided']:.4f} "
          f"green_on_bad {int(((base_st == 'green') & (good == 0)).sum())}\n", flush=True)

    rows = []
    for name, hit in sources.items():
        pr = PO.heldout_degraded(df, cols, {c: pd.Series([np.nan] * len(df)) for c in hit})
        f = PO.figures(pr, good, th)
        st = np.where(pr < red, "red", np.where(pr >= grn, "green", "orange"))
        changed = int((st != base_st).sum())
        flips = int(((st == "green") & (base_st == "red")).sum() + ((st == "red") & (base_st == "green")).sum())
        gob = int(((st == "green") & (good == 0)).sum())
        rows.append({"source": name, "cols": len(hit), "d_log_loss": f["log_loss"] - f0["log_loss"],
                     "red_miss": f["red_miss"], "green_right": f["green_right"], "decided": f["decided"],
                     "calls_changed": changed, "green_red_flips": flips, "green_on_bad": gob,
                     "d_green_on_bad": gob - int(((base_st == "green") & (good == 0)).sum()),
                     "shared_not_simulated": ",".join(SHARED.get(name, []))})
        print(f"  {name:22s} {len(hit):2d} cols | d_ll {rows[-1]['d_log_loss']:+.4f} "
              f"red_miss {f['red_miss']:.4f} calls_changed {changed:3d} flips {flips:2d} "
              f"green_on_bad {gob} ({rows[-1]['d_green_on_bad']:+d})", flush=True)

    if a.null:
        rng = np.random.default_rng(11)
        base_gob = int(((base_st == "green") & (good == 0)).sum())
        nl = []
        for i in range(a.null):
            hit = list(rng.choice(cols, size=a.null_cols, replace=False))
            pr = PO.heldout_degraded(df, cols, {c: pd.Series([np.nan] * len(df)) for c in hit})
            st = np.where(pr < red, "red", np.where(pr >= grn, "green", "orange"))
            nl.append({"seed": i, "calls_changed": int((st != base_st).sum()),
                       "green_red_flips": int(((st == "green") & (base_st == "red")).sum()
                                              + ((st == "red") & (base_st == "green")).sum()),
                       "d_green_on_bad": int(((st == "green") & (good == 0)).sum()) - base_gob})
            print(f"    null seed {i}: {nl[-1]}", flush=True)
        n = pd.DataFrame(nl)
        print(f"\n  null ({a.null} seeds, {a.null_cols} random inputs blanked at predict time):")
        for k in ("calls_changed", "green_red_flips", "d_green_on_bad"):
            print(f"    {k:16s} {n[k].min():+d} to {n[k].max():+d} (mean {n[k].mean():+.1f})")

    out = pd.DataFrame(rows).sort_values("d_green_on_bad", ascending=False)
    pd.set_option("display.width", 240)
    print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        out.to_csv(a.out, index=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
