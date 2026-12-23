"""Re-call the undecided days late in the morning, when two things exist that the 9:15 call never had: the 9am
forecast run (out about 10:20) and one to three more hours of station readings.

Scored only on days the 9:15 hybrid call left undecided. Seasons held out, cutoffs nested, target = good day.
    python training/eleven.py

REJECTED 2026-12-22. At 11am, with the 9am run and live stations, it decided 55% of the 116 undecided days and was
right on 72% of those (greens 27 of 34, reds 19 of 30). The same recipe on 9am inputs alone was right on 77%.
"""
from later import *  # noqa
import later as L
from hybrid import forest, linear, gb, avg, member

L.HOURS = np.array([9.5, 10., 10.5, 11., 11.5, 12.])


def lines(p, y, miss, green, floor=30):
    r = np.quantile(p[y == 1], miss); g = next((c for c in np.arange(.4, .995, .01) if (p >= c).sum() >= floor and y[p >= c].mean() >= green), .995)
    return r, g


def score(lab, m, y, yr, hard, miss=.06, green=.94):
    st = np.empty(len(y), object)
    for k in np.unique(yr):
        q = yr != k; r, g = lines(m[1][k][q], y[q], miss, green); p = m[0][yr == k]; st[yr == k] = np.where(p < r, "red", np.where(p >= g, "green", "orange"))
    gr, rd = hard & (st == "green"), hard & (st == "red"); d = gr | rd
    from sklearn.metrics import roc_auc_score
    print(f"  {lab:38s} auc on hard days {roc_auc_score(y[hard], m[0][hard]):.3f} | greens {gr.sum():3d} right {int(y[gr].sum()):3d} | reds {rd.sum():3d} right {int((1-y[rd]).sum()):3d} | of {hard.sum()} decided {100*d.sum()/hard.sum():.0f}% right {100*np.mean(np.where(gr, y, 1-y)[d]) if d.any() else float('nan'):.0f}%", flush=True)
    return st


if __name__ == "__main__":
    import pickle
    t, now, day, r9 = L.table(); now = [c for c in now if c != "h"]
    s = pd.read_pickle("/tmp/ml/hybrid_status.pkl"); s["date"] = s.date.astype(str); t = t.merge(s[["date", "status"]], on="date"); O = {}
    for h in (10., 10.5, 11., 12.):
        x = t[t.h == h].reset_index(drop=True); y, yr = x.good.values.astype(int), x.year.values; hard = (x.status == "orange").values
        print(f"\n{h:4.1f}h  {len(x)} days, undecided at 9:15: {hard.sum()}, of which good {100*y[hard].mean():.0f}%", flush=True)
        sets = {"9am inputs only (control)": day} if h == 10. else {}
        sets["+ stations now"] = day + now
        if h >= 10.5: sets["+ 9am run"] = day + r9; sets["+ stations now + 9am run"] = day + now + r9
        for lab, c in sets.items():
            X = x[c].values.astype(float); m = avg([member(X, y, yr, gb(l2_regularization=20.)), member(X, y, yr, forest())])
            st = score(lab, m, y, yr, hard); O[h, lab] = (x.date.values, y, yr, hard, m, st); pickle.dump(O, open("/tmp/ml/eleven.pkl", "wb"))
