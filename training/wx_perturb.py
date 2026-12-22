"""Perturb the two survivors of wx_groups.py: the 13-point forecast block (9am) and visibility.
    python training/wx_perturb.py fcst13 | vis | stack
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wx_groups as W  # noqa: E402
from wx_groups import ND, ll, load, fcst13, loyo, loyo_cutoffs, score, day_types  # noqa: E402
from scoreboard import BAND, NOT_LIVE, base_features  # noqa: E402

nine = pd.read_pickle("/tmp/ml/f9_live.pkl"); nine = nine[pd.to_datetime(nine.date).dt.month.between(4, 9)].reset_index(drop=True)
nine["date"] = nine.date.astype(str); nine = nine[[c for c in nine.columns if not c.startswith("me_")]]; C9 = base_features(nine, exclude=NOT_LIVE + BAND)
eve = pd.read_pickle("/tmp/ml/eve.pkl").reset_index(drop=True); eve["date"] = eve.date.astype(str); CE = ND._bundle()["variants"]["hrrr"]["columns"]


def run(lab, df, cols, blk=None, full=True, drop=()):
    if blk is not None: blk = blk.dropna(axis=1, how="all")      # a removed point leaves its gradients blank
    new = [] if blk is None else [c for c in blk.columns if c != "date"]
    t = df if blk is None else df.merge(blk, on="date", how="left"); cc = [c for c in cols if c not in drop] + new
    g = t.good.values.astype(int); p = loyo(t, cc); l = ll(p, g)
    s = score(p, g, loyo_cutoffs(t, cc, .06, .94), np.ones(len(t), bool)) if full else {}
    print(f"{lab:34s} n={len(cc):3d} ll {l.mean():.4f} " + " ".join(f"{k} {100*float(s[k]):.1f}" for k in ("red_miss", "green_right", "decided", "right") if s)
          + "  yrs " + " ".join(f"{l[t.year.values==y].mean():.3f}" for y in sorted(t.year.unique())), flush=True)
    return t, cc, p


if sys.argv[1] == "fcst13":
    raw = load("/tmp/dat", "lag2_hrrr", "run9"); ev = load("/tmp/dat", "_hrrr", "eve")
    b = fcst13(raw)
    if "rest" not in sys.argv:
        run("live", nine, C9); run("7am run, all", nine, C9, b); run("evening run instead", nine, C9, fcst13(ev))
    for lab, hrs in (() if "rest" in sys.argv else (("hours 13-14", ("13:00", "14:00")), ("hours 15-16", ("15:00", "16:00")))):
        ND.VTS = hrs; run(lab, nine, C9, fcst13(raw)); ND.VTS = ("13:00", "14:00", "15:00", "16:00")
    run("without waddell_off", nine, C9, fcst13(raw[raw.point != "waddell_off"]))
    run("without inland points", nine, C9, fcst13(raw[~raw.point.isin(["sac", "modesto", "sjc", "salinas"])]))
    run("inland points only", nine, C9, fcst13(raw[raw.point.isin(["sac", "modesto", "sjc", "salinas", "sfo", "ridge"])]))
    fc = [c for c in b.columns if c != "date"]
    run("wind columns only", nine, C9, b[["date"] + [c for c in fc if "_nw_" in c or "_spd_" in c]])
    run("pressure+temperature only", nine, C9, b[["date"] + [c for c in fc if "grad" in c or "minus" in c]])
    run("forecast block alone (+doy)", nine, ["doy"], b)
else:
    rx = load("/tmp/datx", "_hrrr_x", "eve"); lx = load("/tmp/datx", "lag2_hrrr_x", "run9")
    def v(raw, spec, f="vis_mi", hrs=None):
        r = raw if hrs is None else raw[raw.valid_pt.isin(hrs)]
        return pd.DataFrame({n: r[r.point.isin(p)].groupby("date")[f].mean() for n, p in spec.items()}).reset_index()
    base = {"vi_off": ["waddell_off", "b46012"], "vi_coast": ["waddell", "hmb"]}
    specs = [("vis as tested", base, None), ("other offshore points", {"vi_off": ["anonuevo_off", "b46026"], "vi_coast": ["waddell", "hmb"]}, None),
             ("single points", {"vi_off": ["waddell_off"], "vi_coast": ["waddell"]}, None), ("offshore only", {"vi_off": base["vi_off"]}, None),
             ("coast only", {"vi_coast": base["vi_coast"]}, None), ("hours 13-14", base, ["13:00", "14:00"]), ("hours 15-16", base, ["15:00", "16:00"])]
    if sys.argv[1] == "vis":
        run("NDF-2 live", eve, CE)
        for lab, sp, h in specs: run(lab, eve, CE, v(rx, sp, hrs=h))
    else:
        t = nine.merge(fcst13(load("/tmp/dat", "lag2_hrrr", "run9")), on="date"); c = C9 + [x for x in t.columns if x.startswith("me_")]
        run("9am + fcst13", t, c)
        for lab, sp, h in specs[:3]: run("  + " + lab, t, c, v(lx, sp, hrs=h))
        for name in ("pbl", "cloud", "humid", "gust", "solar"): run("  + " + name, t, c, W.group_cols(lx, name))
        fog = [x for x in C9 if x.startswith(("fog_", "g9_", "g7_"))]; run("  - 27 fog columns", t, c, drop=fog)
