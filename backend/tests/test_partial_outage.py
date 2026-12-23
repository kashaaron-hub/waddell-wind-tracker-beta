"""The partial-outage harness must degrade the right column and only at predict time.

The point of training/partial_outage.py is that an averaged input does not BLANK when one
source stops reporting -- it SHIFTS. If the harness itself silently fell back to the clean
column, or applied the degradation to the training rows too, the run would report "no damage"
for the wrong reason. These guard both.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "..", "training")
sys.path[:0] = [TRAIN, os.path.join(HERE, "..")]

po = pytest.importorskip("partial_outage")


def _frame(n=180):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({
        "date": pd.date_range("2021-04-01", periods=n).astype(str),
        "year": np.repeat([2021, 2022, 2023], n // 3),
        "a": rng.normal(size=n),
        "dwp_valley": rng.normal(size=n),
    })
    d["good"] = (d.a + 0.5 * d.dwp_valley > 0).astype(int)
    return d


def test_swap_reaches_predict_and_changes_the_answer():
    """A degraded column must actually alter the held-out predictions."""
    d = _frame()
    cols = ["a", "dwp_valley"]
    clean = po.heldout_degraded(d, cols)
    hurt = po.heldout_degraded(d, cols, {"dwp_valley": pd.Series(np.full(len(d), np.nan))})
    assert not np.allclose(clean, hurt), "the swap never reached predict_proba"


def test_training_rows_stay_clean():
    """The swap is predict-time only: training on the other years must be unaffected.

    Degrading EVERY row and degrading only the held-out rows would give the same answer if the
    harness were applying the swap before the fit, so compare against a frame whose column is
    genuinely degraded everywhere.
    """
    d = _frame()
    cols = ["a", "dwp_valley"]
    bad = pd.Series(d.dwp_valley.values + 4.0)      # a shifted column, as a real outage gives
    predict_only = po.heldout_degraded(d, cols, {"dwp_valley": bad})
    e = d.copy()
    e["dwp_valley"] = bad.values
    trained_on_bad = po.heldout_degraded(e, cols)
    assert not np.allclose(predict_only, trained_on_bad), \
        "degrading the training rows gives the same answer -- the swap is not predict-time only"


def test_valley_stations_are_the_five_in_the_feature():
    from summer_model import dewpoint_features as D  # noqa: E402
    assert set(po.VALLEY) <= set(D.STS)
    assert len(po.VALLEY) == 5
