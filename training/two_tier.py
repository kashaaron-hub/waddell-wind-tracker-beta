"""The user's two-tier idea (2026-12-28), as two separate tests. Neither touches the live model.

A. VETO LAYER   a gate that can only move a green toward yellow, never the other way.
B. CONFIDENCE CAP   pull the chance toward the month's base rate when the models disagree.

THREE ARMS each: live, the new layer, and the DUMB GLOBAL KNOB at the same cost (A: raise the green line until it
gives up as many good greens; B: shrink every day by one amount). A layer that cannot beat the knob is not worth having.
Gate lines come from the other seasons only. Run first: hybrid.py members (writes the held-out member chances).

    python training/two_tier.py            (about a minute)
"""
from hybrid import *  # noqa: F401,F403
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

MEM = ["5am", "evening", "forest", "linear", "no forecast"]      # the "other opinions"
DIAL = (.025, .05, .10, .15)                                     # share of greens a gate may question
SINGLE = ("sp_me_waddell_off_nw_mean", "sp_me_grad_off_sjc", "sp_mx_pbl_off", "sp_mx_vi_off")


def gate_scores(M, t, inner=None):
    """Higher = more reason to doubt a green. inner=y gives the scores made without season y."""
    get = lambda n: lo(M[n][0] if inner is None else M[n][1][inner])
    Z = np.column_stack([get(n) for n in MEM]); L = get("live")
    out = {"lowest other model": -Z.min(1), "models disagree (spread)": np.column_stack([Z, L]).std(1),
           "stations-only model low": -get("no forecast"), "5am forecast model low": -get("5am"),
           "last night's model low": -get("evening"), "average of others low": -Z.mean(1)}
    out.update({"runs moved: " + c[3:]: t[c].fillna(t[c].median()).values for c in SINGLE})
    return out


def margin(M, g, yr):
    """How far above its own (held-out) green line each day sits: what the global knob ranks by."""
    m = np.zeros(len(g))
    for y in np.unique(yr):
        tr = yr != y; m[~tr] = lo(M[0][~tr]) - lo(np.array([thresholds(M[1][y][tr], g[tr], .06, .94)[1]]))[0]
    return m


def knob_removed(mar, bad, lost_good):
    """Bad greens removed by raising the line until `lost_good` good greens are gone. Counts bad ones on the way, not after."""
    if lost_good == 0: return int(bad[mar < mar[~bad].min()].sum())
    line = np.sort(mar[~bad])[lost_good - 1]
    return int((bad & (mar <= line)).sum())


def arm_a(M, t, g, yr, green, inner_green, lab, rng):
    gs = gate_scores(M, t); inn = {y: gate_scores(M, t, y) for y in np.unique(yr)}
    mar = margin(M["live"], g, yr); G = green; bad = g[G] == 0
    print(f"\nA. {lab}: {G.sum()} greens, {bad.sum()} bad. AUC = how well a score picks the bad ones out (0.5 = coin flip)")
    base = roc_auc_score(bad, -mar[G]); print(f"   {'KNOB (how far over the line)':34s} AUC {base:.2f}")
    rows = []
    for n, s in gs.items():
        auc = roc_auc_score(bad, s[G]); d = []
        for _ in range(400):
            i = rng.integers(0, G.sum(), G.sum())
            if 0 < bad[i].sum() < len(i): d.append(roc_auc_score(bad[i], s[G][i]) - roc_auc_score(bad[i], -mar[G][i]))
        cells = []
        for q in DIAL:
            v = np.zeros(len(g), bool)
            for y in np.unique(yr):
                tr = (yr != y) & inner_green[y]; v[yr == y] = s[yr == y] > np.quantile(inn[y][n][tr], 1 - q)
            v = v[G]; lost, got = int((v & ~bad).sum()), int((v & bad).sum()); k = knob_removed(mar[G], bad, lost)
            cells.append(f"-{lost}g {got}b/{k}b"); rows.append((n, q, lost, got, k))
        print(f"   {n:34s} AUC {auc:.2f} (vs knob {np.percentile(d, 5):+.2f}..{np.percentile(d, 95):+.2f})  " + "  ".join(f"{c:>14s}" for c in cells))
    r = pd.DataFrame(rows, columns=["gate", "dial", "good_lost", "bad_removed", "knob_removed"])
    x = r.bad_removed - r.knob_removed
    print(f"   {len(r)} settings: gate better {(x > 0).sum()}, tied {(x == 0).sum()}, knob better {(x < 0).sum()}   (-lost good greens, bad removed by gate/by knob)")
    return r


def shipped(M, g, yr, ed):
    """The live 9am call, held out: eddy rule, then the second opinion. Same steps as train_hybrid.py."""
    sec = avg([M[x] for x in ("forest all runs", "linear", "5am", "evening")]); main, inn = base_calls(M["live"], g, yr); own, _ = base_calls(sec, g, yr)
    m1 = main.copy(); m1[ed & (m1 == "green")] = "orange"; st = m1.copy()
    for y in np.unique(yr):
        hh = (yr != y) & (inn[y] == "orange"); _, k = hard_cuts(sec[1][y][hh], g[hh], .85, 8)
        st[(yr == y) & (m1 == "orange") & ~ed & (sec[0] >= k)] = "green"
    st[((m1 == "green") & (own == "red")) | ((m1 == "red") & (own == "green"))] = "orange"
    return st


def dial_sweep(M, t, g, yr, green, inner_green, n_null=300):
    """Does a promising gate survive nudging its dial, and does it beat the best of the same search on random gates?"""
    qs = np.arange(.02, .121, .01); mar = margin(M["live"], g, yr)[green]; bad = g[green] == 0; yG = yr[green]
    gs = gate_scores(M, t); inn = {y: gate_scores(M, t, y) for y in np.unique(yr)}

    def gain(v): return int((v & bad).sum()) - knob_removed(mar, bad, int((v & ~bad).sum()))
    print("\nDial nudged 2% to 12%: good greens lost / bad removed / knob's bad removed at the same cost"); best = -99
    for n in gs:
        row = []; per = np.zeros(6, int)
        for q in qs:
            v = np.zeros(len(g), bool)
            for y in np.unique(yr): v[yr == y] = gs[n][yr == y] > np.quantile(inn[y][n][(yr != y) & inner_green[y]], 1 - q)
            v = v[green]; row.append((int((v & ~bad).sum()), int((v & bad).sum()), knob_removed(mar, bad, int((v & ~bad).sum())))); best = max(best, gain(v))
            if abs(q - .05) < 1e-9: per = [int((v & bad & (yG == y)).sum()) for y in np.unique(yr)]
        print(f"   {n:34s} " + " ".join("%d/%d/%d" % r for r in row) + f"   mean gain {np.mean([b - k for _, b, k in row]):+.1f}   bad removed by season at 5%: {per}")
    # null: the knob's own ranking plus noise, i.e. a gate that knows nothing the main model does not
    rng = np.random.default_rng(1); z = np.argsort(np.argsort(-mar)) / len(mar); nb = []
    for _ in range(n_null):
        b = -99
        for _ in range(len(gs)):
            s = z + rng.normal(0, rng.uniform(.1, .6), len(z)); b = max(b, max(gain(s > np.quantile(s, 1 - q)) for q in qs))
        nb.append(b)
    print(f"   best gain anywhere in this search {best:+d}; the same search on {len(gs)} gates that know nothing new: median {np.median(nb):+.0f}, 95th percentile {np.percentile(nb, 95):+.0f}, share at least as good {np.mean(np.array(nb) >= best):.2f}")


def base_rate(t, g, fit, q):
    mo = pd.to_datetime(t.date).dt.month.values; b = {m: g[fit & (mo == m)].mean() for m in np.unique(mo)}
    return lo(np.array([b[m] for m in mo[q]]))


def arm_b(M, src, t, g, yr, lab):
    d_of = lambda y=None: np.column_stack([lo(M[n][0] if y is None else M[n][1][y]) for n in MEM + ["live"]]).std(1)
    LAM, C = np.arange(0, .81, .05), np.arange(.3, 1.21, .05); D = d_of(); nll = lambda p, y: ll(np.clip(p, .005, .995), y).mean()
    shr = {"cap": lambda z, b, d, k: inv(b + (z - b) * np.exp(-k * d)), "knob": lambda z, b, d, k: inv(b + (z - b) * k)}
    out = {}; pick = {}
    for kind, grid in (("cap", LAM), ("knob", C)):
        o, inn = np.zeros(len(g)), {}; pick[kind] = []
        for y in np.unique(yr):
            tr = yr != y; z, d = lo(src[1][y]), d_of(y); b = np.zeros(len(g)); b[tr] = base_rate(t, g, tr, tr); b[~tr] = base_rate(t, g, tr, ~tr)
            k = min(grid, key=lambda k: nll(shr[kind](z[tr], b[tr], d[tr], k), g[tr])); pick[kind].append(round(float(k), 2))
            p = np.full(len(g), np.nan); p[tr] = shr[kind](z[tr], b[tr], d[tr], k); inn[y] = p; o[~tr] = shr[kind](lo(src[0][~tr]), b[~tr], D[~tr], k)
        out[kind] = (o, inn)
    print(f"\nB. {lab}"); res = {"as is": src, **out}
    for n, m in res.items():
        s = np.zeros(len(g))
        for y in np.unique(yr): tr = yr != y; s[~tr] = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.99).fit(m[1][y][tr], g[tr]).predict(m[0][~tr])
        rep(n, m, g, yr); print(f"{'':38s} after calibration (what the page shows): ll {nll(s, g):.4f}   strength per season {pick.get(n, '-')}")
    a, b = (np.array([ll(np.clip(out[k][0][yr == y], .005, .995), g[yr == y]).mean() for y in np.unique(yr)]) for k in ("cap", "knob"))
    print(f"   cap minus knob, log loss by season: {np.round(a - b, 4)}  cap better in {(a < b).sum()} of {len(a)}")


if __name__ == "__main__":
    t, C, a5, ev, tr = table(); g, yr = t.good.values.astype(int), t.year.values; M = pickle.load(open(CACHE, "rb")); rng = np.random.default_rng(0)
    ed = ((t.KHAF_south > .5) | (t["46042_nw"] < 0)).values; main, inn = base_calls(M["live"], g, yr)
    ig = {y: (inn[y] == "green") & ~ed for y in np.unique(yr)}
    r1 = arm_a(M, t, g, yr, (main == "green") & ~ed, ig, "main model, eddy rule on", rng)
    st = shipped(M, g, yr, ed); arm_a(M, t, g, yr, st == "green", ig, "the shipped hybrid call (what riders see)", rng)
    dial_sweep(M, t, g, yr, st == "green", ig)
    r1.to_csv("/tmp/ml/two_tier.csv", index=False)
    arm_b(M, M["live"], t, g, yr, "confidence cap on the main model's chance")
    arm_b(M, avg([M[x] for x in CORE]), t, g, yr, "confidence cap on the averaged chance (what the page's percentage is made from)")
