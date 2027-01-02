"""The EARLY call (5 AM run, leads from about 6:30 to 9:15): does the Week model for the same day help, as it did the evening before?
Needs hybrid_calls.py's cache and global_final.py.   OMP_NUM_THREADS=1 python training/global_early.py"""
from global_five import *  # noqa: F401,F403
EA = ("5am gb", "5am l2", "5am forest", "5am linear")

if __name__ == "__main__":
    e, g, yr = HC.e, HC.g, HC.yr; W = pickle.load(open("/tmp/ml/global_final.pkl", "rb"))["full"]
    if EA[0] not in HC.M:
        R = Parallel(4)(delayed(member)(e[HC.todo[n][0]].values.astype(float), g, yr, HC.todo[n][1]) for n in EA); HC.M.update(zip(EA, R)); pickle.dump(HC.M, open(HC.F, "wb"))
    main, four = HC.M["5am l2"], [HC.M[n] for n in EA]; D = {"live call (5am l2=20)": main, "live %: four": avg(four), "call + week": avg([main, W]), "four + week": avg(four + [W])}
    for n, m in D.items(): print(f"{n:24s} raw {log_loss(g, m[0]):.4f} shown {shown(m, g, yr):.4f} by season " + " ".join(f"{ll(m[0][yr==y], g[yr==y]).mean():.3f}" for y in np.unique(yr)))
    for a, b in ((.06, .94), (.055, .945), (.05, .95)): [tell(f"{n} {a}/{b}", calls(m, g, yr, a, b), g) for n, m in D.items()]
    wid = pd.to_datetime(e.date).dt.strftime("%G%V").values; U = np.unique(wid); ix = [np.where(wid == u)[0] for u in U]; d = ll(D["four + week"][0], g) - ll(D["live %: four"][0], g); bs = [d[np.concatenate([ix[j] for j in np.random.RandomState(i).randint(0, len(U), len(U))])].mean() for i in range(1000)]; print(f"four + week against four: {d.mean():+.4f}, 95% {np.percentile(bs, 2.5):+.4f}..{np.percentile(bs, 97.5):+.4f}")
