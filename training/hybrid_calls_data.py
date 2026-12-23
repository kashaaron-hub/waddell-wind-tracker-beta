"""The evening / early table and the models tried on it (shared by hybrid_calls.py and train_hybrid.py)."""
import pickle
from hybrid import *  # noqa: F401,F403
e = pd.read_pickle("/tmp/ml/eve.pkl").reset_index(drop=True); e["date"] = e.date.astype(str); e = e[["date", "year", "good", "doy", "prev_good"]]
for pre, name, kind in (("a5_", "lag4_hrrr_x", "run9"), ("ev_", "_hrrr_x", "eve")):
    r = load("/tmp/dat", name, kind); b = fcst13(r).merge(extra_frame(r, "mx_"), on="date"); b.columns = ["date"] + [pre + c for c in b.columns[1:]]; e = e.merge(b, on="date", how="left")
g, yr = e.good.values.astype(int), e.year.values
a5, ev = [[c for c in e if c.startswith(p)] for p in ("a5_", "ev_")]; e50, a50 = [[c for c in x if "_mx_" not in c] for x in (ev, a5)]
vis = [c for c in ev if "mx_vi" in c]; F = "/tmp/ml/hybrid_calls.pkl"; M = pickle.load(open(F, "rb")) if os.path.exists(F) else {}
todo = {"ev gb": (e50 + ["doy"], gb()), "ev gb vis": (e50 + vis + ["doy"], gb()), "ev l2": (ev + ["doy"], gb(l2_regularization=20.)), "ev forest": (ev + ["doy"], forest()),
        "ev linear": (ev + ["doy"], lambda: linear()), "5am gb": (a50 + ["doy"], gb()), "5am l2": (a5 + ["doy"], gb(l2_regularization=20.)),
        "5am forest": (a5 + ev + ["doy"], forest()), "5am linear": (a5 + ev + ["doy"], lambda: linear())}
