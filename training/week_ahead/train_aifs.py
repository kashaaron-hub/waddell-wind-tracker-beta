"""Train the April to September models that also read ECMWF's AI model (AIFS), for 2 to 7 days out. Writes backend/waddell/week_aifs.joblib.
The site averages their chance with the one from train_week.py. Inputs: the same table, plus aifs.csv from pull_aifs.py (both kept in
/mnt/project-files/week-ahead/). Scores: aifs_full.py.
    python train_aifs.py TABLE AIFS.csv [--write]"""
import sys

import joblib
import pandas as pd

from train_week import fit, week


def rows(table, aifs):
    t, a = pd.read_pickle(table), pd.read_csv(aifs).dropna(); t["run"] = pd.to_datetime(t.run); a["run"] = pd.to_datetime(a.run)
    t = t.merge(pd.concat([a[["run", "k"]], pd.DataFrame([week.aifs_features(r) for r in a.to_dict("records")], a.index)], axis=1), on=["run", "k"]); A = [c for c in t if c[:2] == "a_"]
    return t, [c for c in t if c[:2] in ("f_", "d_") and c not in ("f_ns", "f_ew")] + ["s1", "c1"] + [c for c in t if c[:2] == "e_"] + A


if __name__ == "__main__":
    t, C = rows(*sys.argv[1:3]); M = {k: {x: y for x, y in fit(t, "summer", k, C).items() if x in ("good", "good_columns")} for k in range(2, 8)}; print(len(t), "rows", len(C), "columns")
    if "--write" in sys.argv: joblib.dump({"version": "2027-01-02", "models": M}, week.AI_FILE, compress=3); print("wrote", week.AI_FILE)
