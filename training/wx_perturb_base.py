"""The candidate 9am table: live inputs + the 13-point forecast block from the 7am run."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from input_value_map import groups  # noqa: E402
from scoreboard import BAND, NOT_LIVE, base_features  # noqa: E402
from wx_groups import fcst13, load  # noqa: E402
_n = pd.read_pickle("/tmp/ml/f9_live.pkl"); _n = _n[pd.to_datetime(_n.date).dt.month.between(4, 9)].reset_index(drop=True); _n["date"] = _n.date.astype(str)
_n = _n[[c for c in _n.columns if not c.startswith("me_")]]
_c = base_features(_n, exclude=NOT_LIVE + BAND); G = groups(_c)
t = _n.merge(fcst13(load("/tmp/dat", "lag2_hrrr", "run9")), on="date", how="left"); C = _c + [c for c in t.columns if c.startswith("me_")]
