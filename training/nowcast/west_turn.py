"""Does the winter live estimate drop too soon when Half Moon Bay swings from south to west?

2026-12-30, 10 AM: Half Moon Bay turned from 200-210 to 260, the estimate fell to 15.6 mph, the Bluff still blew about 25.
One case. Here: every October-March half-hour, each winter held out, sorted by what Half Moon Bay did in the last hour.
Then one fix: tell the model about the swing (Half Moon Bay across-shore wind an hour ago, and its change), against
six runs of random columns.
    python training/nowcast/west_turn.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_winter import *  # noqa: F401,F403
from build_winter import COLS, P, R, RIDE, truth, table, station


def oof(F, cols, y, b):
    e = np.full(len(F), np.nan)
    for w in np.unique(y): te = y == w; e[te] = R(**P).fit(F.loc[~te, cols], b[~te]).predict(F.loc[te, cols])
    return e


if __name__ == "__main__":
    F = table(truth("/tmp/truthbr/ikitesurf_bluff_winter_2021_2026.json"), "/tmp/dat"); y, b = F.winter.values, F.mph.values; x = station("/tmp/dat", "KHAF")
    for back, s in ((0, ""), (60, "_1h"), (120, "_2h")):
        q = pd.DataFrame({"t": F.t - pd.Timedelta(minutes=15 + back), "i": F.index}).sort_values("t"); j = pd.merge_asof(q, x, on="t", tolerance=pd.Timedelta("70min")).sort_values("i")
        F["hd" + s], F["hs" + s] = j.d.values, j.s.values
    F["swing_x_1h"] = F.hs_1h * np.sin(np.radians(F.hd_1h - 315)); F["swing_dx"] = F.KHAF_x - F.swing_x_1h; new = ["swing_x_1h", "swing_dx"]
    S = lambda d, s: d.between(140, 235) & (s >= 6); W = lambda d, s: d.between(236, 300) & (s >= 3)
    was = S(F.hd_1h, F.hs_1h) | S(F.hd_2h, F.hs_2h); turned = (W(F.hd, F.hs) & was).values; south = S(F.hd, F.hs).values; west = (W(F.hd, F.hs) & ~was).values
    rng = np.random.default_rng(0); runs = {"shipped inputs": oof(F, COLS, y, b), "plus the swing": oof(F, COLS + new, y, b)}
    for i in range(6): G = F.assign(_a=rng.normal(size=len(F)), _b=rng.normal(size=len(F))); runs[f"random {i}"] = oof(G, COLS + ["_a", "_b"], y, b)
    e0 = runs["shipped inputs"]; print(len(F), "half-hours")
    for lab, m in (("all", np.ones(len(F), bool)), ("still south", south), ("just turned west", turned), ("west, not just turned", west)):
        r = m & (b >= RIDE); d = F.pt.dt.date[m].nunique()
        print(f"\n{lab}: {m.sum()} half-hours on {d} days, Bluff mean {b[m].mean():.1f}, rideable {100*(b[m] >= RIDE).mean():.0f}% ({r.sum()})")
        for n, e in runs.items():
            v = e - b; print(f"   {n:16s} bias {v[m].mean():+.2f}  typical miss {np.median(np.abs(v[m])):.2f}  mean miss {np.abs(v[m]).mean():.2f}  8+ mph low on {100*(v[m] <= -8).mean():.1f}%  when rideable: bias {v[r].mean():+.1f}, caught {100*(e[r] >= RIDE).mean():.0f}%")
    c = turned & (e0 - b <= -8); print("\njust turned west and 8+ low:", F[c].assign(est=e0[c].round(1))[["pt", "mph", "est", "hd_1h", "hs_1h", "hd", "hs"]].round(1).to_string(index=False))
