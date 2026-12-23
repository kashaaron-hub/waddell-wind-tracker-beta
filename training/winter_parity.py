"""Does the live winter path give the same answer as the training tables? Whole pipeline, every past winter-mode day."""
from winter import *  # noqa
import joblib, json
from waddell import hybrid as HY, config as C
W = pd.concat([pd.read_csv(f"/tmp/dat/{t}_hrrr.csv") for t in TAGS]); T = {k: data(k)[0].set_index("date") for k in ("eve", "run9")}; cols = data("eve")[1]
G = {k: dict(tuple(x.groupby("date"))) for k, x in W[W.kind.isin(["eve", "run9"])].groupby("kind")}
B = HY.bundle(); bad = n = 0; Z = []
r3 = lambda b: {k: (None if v != v else round(float(v), int(sys.argv[1]) if len(sys.argv) > 1 else 15)) for k, v in b.items()}
for d in T["eve"].index[T["eve"].core.values]:
    E = {}
    for k in G: E[k] = {(r.valid_pt, r.point): {q: (None if pd.isna(getattr(r, q)) else float(getattr(r, q))) for q in ("spd_kt", "dir_deg", "mslp_mb", "t_f")} for r in G[k][d].itertuples()}
    live = HY.winter(pd.Timestamp(d).date(), r3(HY.winter_block(E["eve"], "w0_")), r3(HY.winter_block(E["run9"], "w9_")))
    row = {"doy": T["eve"].doy[d], **{"w0_" + c: T["eve"][c][d] for c in cols if c != "doy"}, **{"w9_" + c: T["run9"][c][d] for c in cols if c != "doy"}}
    p = HY._avg(B["winter_day"]["members"], row) * 100; n += 1; Z.append(abs(p - live["raw"])); bad += abs(p - live["raw"]) > 1
print(n, "days; more than 1 point apart:", bad, "| largest", round(max(Z), 2))
