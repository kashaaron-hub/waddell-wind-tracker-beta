"""Does the human forecaster beat our evening model, or help it? (queue item 23, was 16a)

The NWS Coastal Waters Forecast for Pigeon Point to Point Pinos out to 10 miles (PZZ560) is written at about 8:30 PM by Monterey
forecasters who allow for coastal eddies by hand. Scored here on the same days, truth, held-out seasons and cutoffs as our model:
    human rule     good if the forecast northwest wind is strong enough (chance read off the other seasons)
    human model    a small linear model on everything the text says for tomorrow daytime
    evening        our evening model; `+ human` adds the text's numbers to it, against runs of random columns
`--issue night` is the 8-9 PM issue against the evening model; `--issue dawn` is the 2-3 AM issue against the 9 AM model.
Numbers are read from the stored text, never from the exported speed columns: those were blank on all of 2023 (see marine_history.py).
    OMP_NUM_THREADS=1 python training/marine_bench.py --issue night
"""
import argparse, re
from hybrid import *  # noqa: F401,F403
from eddy_track_perturb import shown
from joblib import Parallel, delayed
from marine_history import DIRS, RE_GUST, RE_WIND
from sklearn.metrics import log_loss
HOURS = {"night": ("03", "04"), "dawn": ("09", "10")}
COMPASS = dict(zip("N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split(), np.arange(16) * 22.5))
NIGHT = ("NIGHT", "OVERNIGHT")
RE_SPEED = re.compile(r"(?<!gusts to )(?<!gusts up to )(?<!gusts around )\b(\d+)(?:\s+to\s+(\d+))?\s*(?:kt|knots?)\b", re.I)


def read(text):
    """(direction first named, strongest sustained top speed, strongest gust or that speed) in the wind part of one period."""
    w = re.split(r"\b(?:Seas|Wind waves|Combined seas)\b", str(text))[0]; m = RE_WIND.search(w)
    if not m: return None, np.nan, np.nan
    hi = max(int(b or a) for a, b in RE_SPEED.findall(w)); g = [int(x) for x in RE_GUST.findall(w)]
    return COMPASS[m[1].upper()], hi, max(g + [hi])


def calls(hours, dat="/tmp/dat"):
    """One row per day: what the last issue in those UTC hours said about that day's daytime. In those hours the UTC date of the
    issue IS the day forecast, and the first period that is not a night is its daytime; the weekday is checked."""
    x = pd.concat([pd.read_csv(f"{dat}/{y}_marine.csv") for y in range(2021, 2027)]); x = x[x.product_id.str[8:10].isin(hours) & x.zone.isin(["PZZ560", "PZZ535"])]
    x = x[~x.period.str.upper().apply(lambda p: any(n in p for n in NIGHT))].groupby(["product_id", "zone"], sort=False).first().reset_index()
    x["date"] = pd.to_datetime(x.product_id.str[:8]).dt.strftime("%Y-%m-%d"); wd = pd.to_datetime(x.date).dt.strftime("%a").str.upper()
    named = x.period.isin(["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]); off = named & (x.period != wd); print("weekday does not match:", int(off.sum()), "of", int(named.sum())); x = x[~off]
    x = x.sort_values("product_id").groupby(["date", "zone"]).last().reset_index(); v = x.text.apply(read); d, x["hi"], x["gust"] = v.str[0].astype(float), v.str[1], v.str[2]
    x["nw"] = x.hi * np.cos(np.radians(d - 315)); P = x.pivot(index="date", columns="zone", values=["hi", "gust", "nw"])
    return pd.DataFrame({"hm_nw": P["nw"]["PZZ560"], "hm_gust": P["gust"]["PZZ560"], "hm_bay_nw": P["nw"]["PZZ535"]}).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--issue", default="night"); ap.add_argument("--nulls", type=int, default=12); a = ap.parse_args()
    t, C, _, ev, _ = table(); t = t.merge(calls(HOURS[a.issue]), on="date", how="left"); g, yr = t.good.values.astype(int), t.year.values; hm = ["hm_nw", "hm_gust", "hm_bay_nw"]
    print("share blank by season", t[hm].isna().groupby(t.year).mean().round(3).T.to_dict("list"))
    print("good days by forecast northwest wind, kt:", t.groupby(pd.cut(t.hm_nw, [-50, 5, 10, 15, 20, 25, 60]), observed=True).good.agg(["mean", "size"]).round(2).T.to_dict())
    base = ev + ["doy"] if a.issue == "night" else C; k = len(hm)
    sets = {"our model": t[base], "our model + human": t[base + hm]}
    for s in range(a.nulls): r = np.random.RandomState(s); sets[f"random {s}"] = t[base].assign(**{f"_r{i}": r.normal(size=len(t)) for i in range(k)})
    J = [("human rule", 0, t[["hm_nw"]], lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression())), ("human model", 0, t[hm + ["doy"]], lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression()))]
    J += [(n, l, X, gb(l2_regularization=l)) for l in (1., 20.) for n, X in sets.items()]
    M = Parallel(n_jobs=4)(delayed(member)(X.values.astype(float), g, yr, mk) for _, _, X, mk in J); rows = []; L0 = {}
    for (n, l, _, _), m in zip(J, M):
        r, c = np.zeros(len(g)), np.zeros(len(g))
        for z in np.unique(yr): b = yr != z; r[~b], c[~b] = thresholds(m[1][z][b], g[b], .06, .94)
        o = score(m[0], g, (r, c), np.ones(len(g), bool)); L = np.array([ll(m[0][yr == z], g[yr == z]).mean() for z in np.unique(yr)])
        if n == "our model": L0[l] = L
        rows.append((l, n, log_loss(g, m[0]), shown(m, g, yr), 100 * o["red_miss"], 100 * o["green_right"], 100 * o["decided"], 100 * o["right"], int((L < L0[l]).sum()) if l else -1))
    d = pd.DataFrame(rows, columns="l2 model log_loss calibrated red_miss greens decided right seasons_better".split()); q = d.model.str.startswith("random")
    print(d[~q].round(4).to_string(index=False)); print("random columns"); print(d[q].drop(columns="model").groupby("l2").agg(["min", "max"]).round(4).T.to_string())
