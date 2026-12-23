"""Do the live last-night and 5am inputs equal the hybrid's training table? python training/hybrid_parity.py"""
from hybrid import *  # noqa
from waddell import hybrid as HY, ndf2 as ND
t, C, a5, ev, tr = table(); T = t.set_index("date"); worst = {}; n = 0
ks = ["spd_kt", "dir_deg", "mslp_mb", "t_f", "pbl_ft", "solar_wm2", "vis_mi"]; got = {}
for pre, name, kind in (("a5_", "lag4_hrrr_x", "run9"), ("ev_", "_hrrr_x", "eve")):
    r = load("/tmp/dat", name, kind)
    for d, x in r.groupby("date"):
        d = str(d)[:10]
        if d in T.index:
            f = ND.features({("eve", v["valid_pt"], v["point"]): {k: (None if pd.isna(v.get(k)) else float(v[k])) for k in ks} for v in x.to_dict("records")}, pd.Timestamp(d).date())
            got.setdefault(d, {}).update(HY.run_row(pre, f))
for d, g in got.items():
    row = {c: T.at[d, c] for c in C}; row.update(g); row.update(HY.trend(row)); n += 1
    for c in a5 + ev + tr:
        u, v = row.get(c, np.nan), T.at[d, c]
        if (u != u) != (v != v) or (u == u and abs(u - v) > .002): worst[c] = worst.get(c, 0) + 1
print(n, "days,", len(a5 + ev + tr), "inputs; inputs that ever differ:", dict(sorted(worst.items(), key=lambda z: -z[1])[:12]))
