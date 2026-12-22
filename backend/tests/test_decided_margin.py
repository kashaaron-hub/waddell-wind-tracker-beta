"""The `decided` gate, widened 2026-12-22 and kept under review.

A column of pure random numbers moves `decided` by up to 1.7 points, so a gate at zero rejected
candidates on noise -- Froude by -1.7, the fog-field PCA by -1.0. The gate now allows a drop up to
DECIDED_MARGIN and flags any candidate that passes only because of it.
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "training"))
from scoreboard import DECIDED_MARGIN, verdict  # noqa: E402


def frame(decided_old=0.78, decided_new=0.78, miss=0.05, green=0.95, right=0.88,
          miss_new=None, green_new=None):
    """Minimal overall+year table, with everything except `decided` comfortably passing."""
    rows = []
    # verdict() pivots the day-type groups too, so at least one must be present
    for group in ["overall", "spring clearing", "summer thermal",
                  "year 2021", "year 2022", "year 2023"]:
        for model in ("old", "new"):
            rows.append({"group": group, "model": model, "days": 100,
                         "red_miss": (miss_new if model == "new" and miss_new is not None else miss),
                         "green_right": (green_new if model == "new" and green_new is not None else green),
                         "decided": decided_new if model == "new" else decided_old,
                         "right": right})
    return pd.DataFrame(rows)


def test_margin_is_wider_than_the_noise_it_was_set_for():
    """1.7 points is the measured one-column null spread; the gate must sit outside it."""
    assert DECIDED_MARGIN >= 0.017


def test_small_drop_no_longer_fails():
    """A 1.0-point drop is what killed the fog PCA. Inside the noise, so it must not reject."""
    passed, why = verdict(frame(0.78, 0.77), miss=0.06, green=0.94)
    assert passed
    assert why["on_decided_margin"] is True, "a pass that depends on the widening must be flagged"


def test_froude_sized_drop_no_longer_fails():
    passed, why = verdict(frame(0.78, 0.763), miss=0.06, green=0.94)
    assert passed and why["on_decided_margin"] is True


def test_large_drop_still_fails():
    """The gate is widened, not removed: a candidate that really wrecks decisiveness still dies."""
    passed, _ = verdict(frame(0.78, 0.70), miss=0.06, green=0.94)
    assert not passed


def test_improvement_is_not_flagged_as_margin_pass():
    passed, why = verdict(frame(0.78, 0.80), miss=0.06, green=0.94)
    assert passed and why["on_decided_margin"] is False


def test_widening_does_not_rescue_a_candidate_failing_elsewhere():
    """Red misses and greens right are untouched by this change: a candidate that gives up a
    small amount of decidedness AND gets worse on a real criterion still fails."""
    assert not verdict(frame(0.78, 0.77, miss_new=0.09), miss=0.06, green=0.94)[0]
    assert not verdict(frame(0.78, 0.77, green_new=0.80), miss=0.06, green=0.94)[0]
