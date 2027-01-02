"""Same idea for TODAY: the 9 AM call with the Week model at one day out (yesterday's 12Z global runs) averaged in.

`main` is the one model that makes the call; `core six` is the average whose calibrated chance riders see.
    OMP_NUM_THREADS=1 python training/global_today.py
"""
from global_tradeoff import *  # noqa: F401,F403

if __name__ == "__main__":
    t, M = pickle.load(open(CACHE2, "rb")); g, yr = t.good.values.astype(int), t.year.values; wk = M["week"]; H6 = pickle.load(open(CACHE, "rb")); t2 = table()[0]; assert (t2.date.values == t.date.values).all()
    main, six = H6["live"], avg([H6[n] for n in CORE]); ed = ((t2.KHAF_south > .5) | (t2["46042_nw"] < 0)).values; print("eddy days", ed.sum())
    C = {"main model (makes the call)": main, "main + week 0.15": mix([main, wk], [.85, .15]), "main + week 0.3": mix([main, wk], [.7, .3]), "core six": six, "six + week (7 equal)": avg([H6[n] for n in CORE] + [wk]), "six + week 0.3": mix([six, wk], [.7, .3]), "six + week 0.15": mix([six, wk], [.85, .15])}
    for miss, green in ((.06, .94), (.05, .95), (.04, .96)):
        for lab, m in C.items():
            c = calls(m, g, yr, miss, green); e = c.copy(); e[ed & (e == 2)] = 1; tell(f"{lab} @ {miss}/{green}", c, g)
            if miss == .06: tell("      with the eddy rule", e, g)
    for lab, m in C.items(): print(f"{lab:30s} raw {log_loss(g, m[0]):.4f} shown {shown(m, g, yr):.4f} | eddy days {log_loss(g[ed], m[0][ed]):.4f}, by season " + " ".join(f"{ll(m[0][yr==y], g[yr==y]).mean():.3f}" for y in np.unique(yr)))
    wid = pd.to_datetime(t.date).dt.strftime("%G%V").values; U = np.unique(wid); ix = [np.where(wid == u)[0] for u in U]
    for a, b in (("main model (makes the call)", "main + week 0.3"), ("core six", "six + week (7 equal)"), ("core six", "six + week 0.3")):
        d = ll(C[b][0], g) - ll(C[a][0], g); bs = [d[np.concatenate([ix[j] for j in np.random.RandomState(i).randint(0, len(U), len(U))])].mean() for i in range(1000)]; print(f"{b} against {a}: {d.mean():+.4f}, 95% {np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}")
