"""Winter south-wind days: windy at the Bluff (2 h at 16.7 mph) with the wind from 130-240.

The stored direction label averages in HRRR, which is also the input. So here the direction is rebuilt from STATIONS
ONLY (Half Moon Bay airport, buoys 46012 and 46026, noon-5pm) and the test repeated. Whole winters held out.
    python training/winter_south.py"""
from winter import *  # noqa
from hybrid import member, avg, gb, forest, linear
from sklearn.metrics import roc_auc_score
import warnings; warnings.filterwarnings("ignore")


def station_dir():
    out = {}
    for tag in TAGS:
        for sid in ("KHAF", "46012", "46026"):
            try: x = pd.read_csv(f"/tmp/dat/{tag}_{sid}.csv")
            except Exception: continue
            if "valid" in x: v, s, d = pd.to_datetime(x.valid, errors="coerce", utc=True), pd.to_numeric(x.sknt, errors="coerce"), pd.to_numeric(x.drct, errors="coerce")
            elif "observed_at" in x: v, s, d = pd.to_datetime(x.observed_at, errors="coerce", utc=True, format="mixed"), x.speed_kt, x.direction_deg
            else: continue
            v = v.dt.tz_convert("America/Los_Angeles"); k = v.dt.hour.between(12, 16) & (s >= 4) & d.notna()
            for day, g in pd.DataFrame({"d": v.dt.strftime("%Y-%m-%d"), "u": np.sin(np.radians(d)), "v": np.cos(np.radians(d))})[k].groupby("d"): out.setdefault(day, []).append((g.u.mean(), g.v.mean()))
    return pd.Series({k: np.degrees(np.arctan2(sum(a for a, _ in v), sum(b for _, b in v))) % 360 for k, v in out.items()})


def tables():
    E, cols, _ = data("eve"); R, _, _ = data("run9"); assert list(E.date) == list(R.date)
    d = station_dir().reindex(E.date).values; w = E.speed_good.astype(int).values; old = E.dir.values.astype(float)
    return E, R, cols, w, d, ((w == 1) & (d >= 130) & (d <= 240)).astype(int), ((w == 1) & (old >= 130) & (old <= 240)).astype(int)


def stat(m, y, W, miss, green):
    s = np.empty(len(y), object)
    for k in np.unique(W): q = W != k; r, g = lead(m[1][k][q], y[q], miss, green); p = m[0][W == k]; s[W == k] = np.where(p < r, "red", np.where(p >= g, "green", "orange"))
    return s


if __name__ == "__main__":
    E, R, cols, w, d, y, yo = tables(); c, W = E.core.values, E.winter.values
    print("windy days", w.sum(), "no station direction on", int((np.isnan(d) & (w == 1)).sum()), "| south by stations", y.sum(), "by old label", yo.sum(), "both", (y & yo).sum(), "| winter mode", y[c].sum())
    mk = [gb(l2_regularization=20.), forest(), lambda: linear()]; O = {}
    for lab, T in (("eve", E), ("run9", R)): O[lab] = avg([member(T[cols].values.astype(float), y, W, f) for f in mk])
    O["both"] = avg([O["eve"], O["run9"]])
    for lab, m in O.items():
        for a, b in ((.03, .8), (.06, .8), (.1, .7), (.1, .8), (.1, .9)): show(f"{lab} miss {a} green {b}", stat(m, y, W, a, b), y, m[0], c)
    s = stat(O["both"], y, W, .06, .8); g = c & (s == "green"); print("greens that were not south-windy days:", int((g & (y == 0)).sum()), "| of them windy from elsewhere", int((g & (y == 0) & (w == 1)).sum()), "| merely not windy enough", int((g & (w == 0)).sum()))
    for k in np.unique(W): q = c & (W == k); print(k, "south days", y[q].sum(), "greens", (q & (s == "green")).sum(), "right", y[q & (s == "green")].sum(), "missed", (q & (y == 1) & (s == "red")).sum())
    naive = np.array([1 if (r >= 13) else 0 for r in np.nan_to_num(-E.e_waddell_nw_mean.values)]); print("plain rule, evening forecast 13+ kt from the southeast quarter:", naive[c].sum(), "right", y[c & (naive == 1)].sum())
    pickle = __import__("pickle"); pickle.dump((E[["date"]], y, W, c, O), open("/tmp/ml/winter_south.pkl", "wb"))
