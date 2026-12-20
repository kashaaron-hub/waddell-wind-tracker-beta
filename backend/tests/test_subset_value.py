"""The hard-day ledger: what a candidate does to the days the baseline got wrong.

Asked by the user 2026-12-20: could a variable that is null on average still be carrying the
days we get wrong? The scoreboard cannot answer it -- with 484 good days one recovered missed
good moves red miss 0.21 points against a floor +-0.4 points wide, so a fix of one to three days
is invisible by construction. This ledger asks it directly, and the noise floor on that same
subset is what decides (2026-12-17 subset rule).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
from subset_value import hard_day_ledger


def arr(*v):
    return np.array(v, dtype=bool)


def test_a_recovered_missed_good_is_counted_and_a_new_one_is_subtracted():
    good = np.array([1, 1, 1, 1])
    base_red = arr(True, True, False, False)        # days 0,1 are missed goods
    new_red = arr(False, True, True, False)         # day 0 recovered, day 2 newly broken
    none = arr(False, False, False, False)
    led = hard_day_ledger(good, base_red, none, new_red, none)
    assert led["missed"] == 2 and led["fixed_missed"] == 1 and led["new_missed"] == 1
    assert led["net_missed"] == 0 and led["net"] == 0


def test_a_withdrawn_wrong_green_counts_and_a_new_one_is_subtracted():
    good = np.array([0, 0, 0])
    base_grn = arr(True, False, False)              # day 0 is a wrong green
    new_grn = arr(False, True, False)               # withdrawn, but day 1 newly greened
    none = arr(False, False, False)
    led = hard_day_ledger(good, none, base_grn, none, new_grn)
    assert led["wrong"] == 1 and led["fixed_wrong"] == 1 and led["new_wrong"] == 1
    assert led["net_wrong"] == 0


def test_a_candidate_that_changes_nothing_scores_zero():
    good = np.array([1, 1, 0, 0])
    red = arr(True, False, False, False)
    grn = arr(False, False, True, False)
    led = hard_day_ledger(good, red, grn, red, grn)
    assert led["missed"] == 1 and led["wrong"] == 1
    assert led["fixed_missed"] == 0 and led["fixed_wrong"] == 0 and led["net"] == 0


def test_a_good_day_the_baseline_already_called_right_is_not_counted_as_recovered():
    """Only days the BASELINE got wrong are in the numerator; otherwise every candidate
    'recovers' the days nobody missed."""
    good = np.array([1, 1])
    base_red = arr(False, False)
    new_red = arr(False, False)
    none = arr(False, False)
    led = hard_day_ledger(good, base_red, none, new_red, none)
    assert led["missed"] == 0 and led["fixed_missed"] == 0


def test_damage_to_previously_correct_days_cannot_be_hidden():
    """A candidate that recovers two misses while breaking four clean days nets negative."""
    good = np.array([1, 1, 1, 1, 1, 1])
    base_red = arr(True, True, False, False, False, False)
    new_red = arr(False, False, True, True, True, True)
    none = arr(*([False] * 6))
    led = hard_day_ledger(good, base_red, none, new_red, none)
    assert led["fixed_missed"] == 2 and led["new_missed"] == 4 and led["net"] == -2
