"""The shipped bundle's regularisation must match the baseline every measurement tool uses.

2026-12-21. `scoreboard.PARAMS` is the baseline for null_check, perturb, subset_value and the
figure generators; `train_shadow.py` trains what actually ships. If those two drift
apart, every future candidate is judged against a model we do not deploy -- the same class of
fault as the stale labels (12-15) and the typed page figures (12-16), both of which went
unnoticed for days because nothing compared the two sides.
"""
import sys
from pathlib import Path

import joblib
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

BUNDLE = ROOT / "backend" / "waddell" / "summer_ml.joblib"


def test_scoreboard_params_match_the_shipped_bundle():
    from scoreboard import PARAMS
    bundle = joblib.load(BUNDLE)
    shipped = {name: v.get("l2") for name, v in bundle["variants"].items()}
    assert all(v is not None for v in shipped.values()), (
        f"bundle has no l2 recorded ({shipped}); retrain with train_shadow.py")
    assert set(shipped.values()) == {PARAMS["l2_regularization"]}, (
        f"shipped l2 {shipped} != scoreboard PARAMS "
        f"{PARAMS['l2_regularization']} — one of them is stale")


def test_bundle_still_carries_everything_the_live_path_reads():
    bundle = joblib.load(BUNDLE)
    for name, v in bundle["variants"].items():
        for k in ("model", "columns", "red_below", "green_from", "red_below_eddy", "calib"):
            assert k in v, f"{name} lost {k}"
        assert len(v["columns"]) > 50
