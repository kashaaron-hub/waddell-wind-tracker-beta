"""Queue item 22: what happens to the evening model the day HRRR is replaced by RRFS?

RRFS has been saved since 2026-08-13, so the last seven weeks of the 2026 season can be read both ways. The evening model is
trained on 2021-25 (HRRR), then asked about each of those days twice: once with HRRR's inputs, once with RRFS's in the same
columns. Same runs (00Z), same hours (1-4 PM), same points. `shifted` removes each column's average RRFS-minus-HRRR difference,
measured on the OTHER days only. Both models that matter are tried: l2 = 1 (ships) and l2 = 20.
The `5am` run is the same test on the 5 AM member. `blend` is the pair that answers live: wind, pressure and temperature, averaged
with the same plus forecast visibility.
    python training/rrfs_swap.py <2026_rrfs_x.csv> [eve|run9]
"""
import sys
from hybrid import *  # noqa: F401,F403
from sklearn.metrics import log_loss


def block(r, pre):
    b = fcst13(r).merge(extra_frame(r, "mx_"), on="date"); b.columns = ["date"] + [pre + c for c in b.columns[1:]]
    return b.set_index("date")


if __name__ == "__main__":
    kind = (sys.argv + ["eve"])[2]; pre, name = ("ev_", "2026_hrrr_x") if kind == "eve" else ("a5_", "2026lag4_hrrr_x")
    t, _, a5, ev, _ = table(); ev = ev if kind == "eve" else a5; R = pd.read_csv(sys.argv[1]).query("kind == @kind"); H6 = pd.read_csv(f"/tmp/dat/{name}.csv").query("kind == @kind")
    k = ["date", "valid_pt", "point"]; j = H6.merge(R, on=k, suffixes=("_h", "_r")); print(j.date.nunique(), "days in both,", len(j), "point-hours")
    rows = []
    for p, x in j.groupby("point"):
        nw = lambda s: x[f"spd_kt_{s}"] * np.cos(np.radians(x[f"dir_deg_{s}"] - 315))
        rows.append((p, x.spd_kt_h.mean(), (x.spd_kt_r - x.spd_kt_h).mean(), (x.spd_kt_r - x.spd_kt_h).abs().mean(), nw("h").corr(nw("r")), (x.mslp_mb_r - x.mslp_mb_h).mean(), (x.t_f_r - x.t_f_h).mean(), (x.pbl_ft_r - x.pbl_ft_h).mean(), (x.vis_mi_r - x.vis_mi_h).mean()))
    print(pd.DataFrame(rows, columns="point hrrr_kt rrfs_minus abs_diff nw_corr mslp_diff t_diff pbl_diff vis_diff".split()).round(2).to_string(index=False))
    b = block(R, pre); d = t[(t.year == 2026) & t.date.isin(b.index)].reset_index(drop=True); g = d.good.values.astype(int); print(len(d), "labelled days,", g.sum(), "good")
    Hx, Rx = d[ev].reset_index(drop=True), b.loc[d.date, ev].reset_index(drop=True); D = Rx - Hx; S = Rx - (D.sum() - D.fillna(0)) / (D.notna().sum() - 1)
    print("columns that move most, in HRRR standard deviations:", (D.mean() / t[ev].std()).sort_values(key=abs, ascending=False).head(8).round(2).to_dict())
    tr = t[t.year < 2026]; gt, yt = tr.good.values.astype(int), tr.year.values; n = len(d)
    plain = [c for c in ev if "_me_" in c]; vis = plain + [c for c in ev if "_vi_" in c]
    for lab, l2, groups in (("all, l2=1", 1., [ev]), ("all, l2=20", 20., [ev]), ("blend", 1., [plain, vis])):
        mk, oof, P = gb(l2_regularization=l2), np.zeros(len(tr)), {k: np.zeros(n) for k in ("HRRR", "RRFS", "RRFS shifted")}
        for cs in groups:
            X = tr[cs + ["doy"]].values.astype(float); m = mk().fit(X, gt)
            for y in np.unique(yt): oof[yt == y] += mk().fit(X[yt != y], gt[yt != y]).predict_proba(X[yt == y])[:, 1] / len(groups)
            for nm, Z in zip(P, (Hx, Rx, S)): P[nm] += m.predict_proba(np.column_stack([Z[cs].values.astype(float), d.doy]))[:, 1] / len(groups)
        lo, hi = thresholds(oof, gt, .06, .94)
        c0 = np.digitize(P["HRRR"], [lo, hi])
        for nm, p in P.items():
            c = np.digitize(p, [lo, hi]); dl = ll(p, g) - ll(P["HRRR"], g); bs = [dl[np.random.RandomState(i).randint(0, n, n)].mean() for i in range(1000)]
            print(f"{lab:10s} {nm:13s} ll {log_loss(g, p):.3f} (vs HRRR {dl.mean():+.3f}, 90% {np.percentile(bs, 5):+.3f}..{np.percentile(bs, 95):+.3f}) greens {(c == 2).sum()} right {g[c == 2].sum()} | reds {(c == 0).sum()} wrong {g[c == 0].sum()} | yellow {(c == 1).sum()} | same call {np.mean(c == c0):.0%} | red<->green {np.sum(abs(c - c0) == 2)}")
