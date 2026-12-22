"""Which inputs matter on which days, and what happens when one dies.

Three measurements on the live 9am table, all leave-one-year-out:
  A. RETRAIN WITHOUT a group: log-loss change per condition (how much the group is worth, by day kind).
     Reference: the same with random 8-column sets dropped, because any refit moves the numbers.
  B. FED A BLANK: the full model, with a group blanked only at prediction time -- what a live outage
     actually is (queue 10b step 2). Retraining without an input is a different question.
  C. OUTAGE-TRAINED: the same model trained on the real rows plus copies with each group blanked,
     then scored intact and under each outage. One model, no rules about when to trust what.

    python training/input_value_map.py --table /tmp/ml/f9_live.pkl --out /tmp/ml/value_map.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoreboard import BAND, NOT_LIVE, PARAMS, base_features  # noqa: E402


def groups(cols):
    g = {"buoys": [c for c in cols if c[:5] in ("46012", "46042", "46026")],
         "coast_wind": [c for c in cols if c.split("_")[0] in ("KHAF", "KMRY", "KSFO", "KOAK", "KSQL") or c == "fp_nw"],
         "gradients": [c for c in cols if c.startswith("grad")],
         "inland_heat": [c for c in cols if c in ("sac_t", "sac_sfo_dt", "sac_tmax_yday", "KLVK_t", "KSJC_t",
                                                  "KMOD_t", "KSNS_t", "lvk_haf_dt", "dwp_valley")],
         "hrrr_9am": [c for c in cols if c.startswith("h_") and c not in ("h_fc_nw_mean", "h_fc_nw_max", "h_eve_nw_mean")],
         "hrrr_fcst": ["h_fc_nw_mean", "h_fc_nw_max", "h_eve_nw_mean"] + [c for c in cols if c.startswith("me_")],
         "fog": [c for c in cols if c.startswith(("fog_", "g9_", "g7_"))],
         "marine": ["marine_layer_ft", "wt_mry"]}
    used = [c for v in g.values() for c in v]
    assert len(used) == len(set(used)) and set(used) == set(cols) - {"doy"}, set(cols) - set(used)
    return g


def conditions(df):
    doy = pd.to_datetime(df.date).dt.dayofyear.values
    t3 = lambda s, hi: (s >= s.quantile(2 / 3)).values if hi else (s <= s.quantile(1 / 3)).values
    return {"all": np.ones(len(df), bool), "spring": doy < 167, "summer": doy >= 167,
            "eddy": ((df.KHAF_south > 0.5) | (df["46042_nw"] < 0)).values,
            "46012_up": df["46012_nw"].notna().values, "46012_down": df["46012_nw"].isna().values,
            "fog_heavy": t3(df.g9_near, True), "fog_light": t3(df.g9_near, False),
            "inland_hot": t3(df.sac_tmax_yday, True), "inland_cool": t3(df.sac_tmax_yday, False),
            "grad_strong": t3(df.grad, True), "grad_weak": t3(df.grad, False)}


def ll(p, g):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(g * np.log(p) + (1 - g) * np.log(1 - p))


def fit_folds(df, cols, augment=None):
    out = {}
    for y in sorted(df.year.unique()):
        tr = df[df.year != y]
        if augment:
            parts = [tr]
            for gc in augment.values():
                b = tr.copy(); b[gc] = np.nan; parts.append(b)
            tr = pd.concat(parts, ignore_index=True)
        out[y] = HistGradientBoostingClassifier(**PARAMS).fit(tr[cols], tr.good)
    return out


def predict(models, df, cols, blank=None):
    pr = np.zeros(len(df))
    for y, m in models.items():
        te = (df.year == y).values
        X = df.loc[te, cols].copy()
        if blank:
            X[blank] = np.nan
        pr[te] = m.predict_proba(X)[:, 1]
    return pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="/tmp/ml/f9_live.pkl")
    ap.add_argument("--out", default="/tmp/ml/value_map.csv")
    ap.add_argument("--noise-seeds", type=int, default=10)
    a = ap.parse_args()
    df = pd.read_pickle(a.table)
    df = df[pd.to_datetime(df.date).dt.month.between(4, 9)].reset_index(drop=True)
    cols = base_features(df, exclude=NOT_LIVE + BAND)
    G, C = groups(cols), conditions(df)
    g = df.good.values.astype(int)
    base_m = fit_folds(df, cols)
    base = ll(predict(base_m, df, cols), g)
    rows = []
    rec = lambda test, grp, d, pr=None: rows.extend(
        {"test": test, "group": grp, "cond": c, "days": int(m.sum()), "dll": float(d[m].mean())} for c, m in C.items())
    print("days per condition:", {c: int(m.sum()) for c, m in C.items()}, flush=True)
    print(f"baseline log loss {base.mean():.4f}", flush=True)

    # A. retrain without, plus a refit-noise reference
    for name, gc in G.items():
        keep = [c for c in cols if c not in gc]
        rec("A_retrain_without", name, ll(predict(fit_folds(df, keep), df, keep), g) - base)
        print("A", name, len(gc), flush=True)
    rng = np.random.default_rng(0)
    for s in range(a.noise_seeds):
        drop = list(rng.choice([c for c in cols if c != "doy"], 8, replace=False))
        keep = [c for c in cols if c not in drop]
        rec("A_noise_ref", f"rand8_{s}", ll(predict(fit_folds(df, keep), df, keep), g) - base)
    # B. fed a blank (the live outage)
    for name, gc in G.items():
        rec("B_fed_blank", name, ll(predict(base_m, df, cols, blank=gc), g) - base)
    # C. outage-trained model: intact, and under each outage, against the SAME baseline
    aug_m = fit_folds(df, cols, augment=G)
    rec("C_outage_trained", "intact", ll(predict(aug_m, df, cols), g) - base)
    for name, gc in G.items():
        rec("C_outage_trained", name, ll(predict(aug_m, df, cols, blank=gc), g) - base)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
