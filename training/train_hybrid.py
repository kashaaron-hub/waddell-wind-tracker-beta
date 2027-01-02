"""Train backend/waddell/hybrid.joblib and write the held-out statuses the page's figures are made from.
    python training/train_hybrid.py        (run first: hybrid.py members, hybrid_calls.py, winter_members.py)
"""
import pickle
from hybrid import *  # noqa: F401,F403
import hybrid_calls_data as HC  # noqa: E402
from winter import data as wdata, lead  # noqa: E402
from sklearn.isotonic import IsotonicRegression
import joblib
from waddell import hybrid as HY  # noqa: E402

OUT = os.path.join(HERE, "..", "backend", "waddell", "hybrid.joblib")


def iso(p, g, m=None):
    m = np.ones(len(g), bool) if m is None else m
    i = IsotonicRegression(out_of_bounds="clip", y_min=.01, y_max=.99).fit(p[m], g[m]); return [i.X_thresholds_.tolist(), i.y_thresholds_.tolist()]


def fit(df, cols, mk, g): return {"model": mk().fit(HY.tidy(df[cols].values.astype(float)), g), "columns": list(cols)}


B = {}
# ---- summer 9am
t, C, a5, ev, tr = table(); g, yr = t.good.values.astype(int), t.year.values; M = pickle.load(open(CACHE, "rb"))
S5, SE = a5 + ["doy"], ev + ["doy"]; ALL = C + a5 + ev + tr; slow = dict(learning_rate=.02, max_iter=400, max_leaf_nodes=8, l2_regularization=10., max_features=.3, random_state=0)
F = {"forest all runs": fit(t, ALL, forest(), g), "linear": fit(t, C, lambda: linear(), g), "5am": fit(t, S5, gb(), g), "evening": fit(t, SE, gb(), g),
     "slow all runs": fit(t, ALL, gb(**slow), g), "live l2=20": fit(t, C, gb(l2_regularization=20.), g)}
SEC = ["forest all runs", "linear", "5am", "evening"]; sec, core = avg([M[x] for x in SEC]), avg([M[x] for x in CORE])
main, _ = base_calls(M["live"], g, yr); h = main == "orange"
B["nine"] = {"second": [F[x] for x in SEC], "own": list(map(float, thresholds(sec[0], g, .06, .94))), "hard": [-1.0, float(hard_cuts(sec[0][h], g[h], .85, 8)[1])],
             "chance": [F[x] for x in CORE], "calib": iso(core[0], g)}
# Greens and take-backs only: its reds on hard days were right 12 of 16, and good days called red rose 5.0 -> 5.8%.
# the live logic exactly, held out: the eddy rule first, then the second opinion
ed = ((t.KHAF_south > .5) | (t["46042_nw"] < 0)).values; m1 = main.copy(); m1[ed & (m1 == "green")] = "orange"
Sown, _ = base_calls(sec, g, yr); st = m1.copy(); _, inn = base_calls(M["live"], g, yr)
for y in np.unique(yr):
    a, b = yr != y, yr == y; hh = a & (inn[y] == "orange"); r, k = hard_cuts(sec[1][y][hh], g[hh], .85, 8); u = b & (m1 == "orange")
    st[u & ~ed & (sec[0] >= k)] = "green";
st[((m1 == "green") & (Sown == "red")) | ((m1 == "red") & (Sown == "green"))] = "orange"
tell("main (eddy rule on)", m1, g, yr); tell("hybrid (eddy rule on)", st, g, yr, m1); print("lines", B["nine"]["own"], B["nine"]["hard"])
pd.DataFrame({"date": t.date, "status": st, "main": m1}).to_pickle("/tmp/ml/hybrid_status.pkl")
# ---- evening and early
e, g2, yr2, X = HC.e, HC.g, HC.yr, HC.todo; M2 = pickle.load(open(HC.F, "rb"))
EV = ["ev gb", "ev gb vis", "ev l2", "ev forest", "ev linear"]; EA = ["5am gb", "5am l2", "5am forest", "5am linear"]
f2 = {n: fit(e, X[n][0], X[n][1], g2) for n in EV + EA}
B["evening"] = {"chance": [f2[n] for n in EV], "calib": iso(avg([M2[n] for n in EV])[0], g2)}
# the Week tab's chance as a sixth member: its own calibration (run global_five.py and global_final.py first)
B["evening"]["calib_week"] = iso(avg([M2[n] for n in EV] + [pickle.load(open("/tmp/ml/global_final.pkl", "rb"))["full"]])[0], g2)
from global_final import six_call  # noqa: E402
B["evening"]["six"] = six_call(avg([M2[n] for n in EV] + [pickle.load(open("/tmp/ml/global_final.pkl", "rb"))["full"]]), g2, yr2)
o = M2["5am l2"]; r, k = thresholds(o[0], g2, .06, .94); s, _ = base_calls(o, g2, yr2); tell("early call, 5am l2=20", s, g2, yr2)
B["early"] = {"main": {**f2["5am l2"], "red": float(r), "green": float(k), "calib": iso(o[0], g2)}, "chance": [f2[n] for n in EA], "calib": iso(avg([M2[n] for n in EA])[0], g2),
              "test": {"green_right": float(g2[s == "green"].mean()), "red_miss": float((s[g2 == 1] == "red").mean()), "decided": float((s != "orange").mean())}}
# ---- winter
O = pickle.load(open("/tmp/ml/winter_members.pkl", "rb")); mk = {"gb": gb(), "l2": gb(l2_regularization=20.), "forest": forest(), "linear": lambda: linear()}; D = {}
for kind, pre in (("eve", "w0_"), ("run9", "w9_")):
    w, cols, _ = wdata(kind); w = w.rename(columns={c: pre + c for c in cols if c != "doy"}); D[kind] = (w, [c if c == "doy" else pre + c for c in cols])
def wfit(kind): w, c = D[kind]; return [fit(w, c, m, w.good.values.astype(int)) for m in mk.values()]
a, b = O["eve"], O["run9"]; info = a[0]; y, c, W = info.good.values.astype(int), info.core.values, info.winter.values
me, m9 = avg(list(a[1].values())), avg(list(b[1].values())); fe, f9 = wfit("eve"), wfit("run9")
for name, m, mem in (("winter_eve", me, fe), ("winter_day", avg([me, m9]), fe + f9)):
    s = np.empty(len(y), object)
    for z in np.unique(W): q = (W != z) & c; r, k = lead(m[1][z][q], y[q], .06, .8); p = m[0][W == z]; s[W == z] = np.where(p < r, "red", np.where(p >= k, "green", "orange"))
    r, k = lead(m[0][c], y[c], .06, .8); gr = c & (s == "green")
    B[name] = {"members": mem, "red": float(r), "green": float(k), "calib": iso(m[0], y, c),
               "test": {"greens": int(gr.sum()), "green_right": float(y[gr].mean()), "missed": int((c & (y == 1) & (s == "red")).sum()), "good": int(y[c].sum()), "yellow": float((s[c] == "orange").mean())}}
    print(name, B[name]["test"], round(r, 3), round(k, 3))
joblib.dump(B, OUT, compress=3); print(os.path.getsize(OUT) // 1024, "KB")
