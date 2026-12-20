"""The --judge line must be validated before the null runs, not after them.

2026-12-20: a run of `null_check.py --seeds 12` with `--judge green=...,decided=...,right=...`
printed the whole null table and then died with a bare `KeyError: 'green'` -- the scoreboard
prints "greens right" and null_check keys it "grn". Half an hour of compute, thrown away on a
name. Long names are accepted now, and anything unrecognised fails immediately.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
from null_check import KEYS, parse_judge


def test_the_scoreboards_own_column_names_are_accepted():
    got = parse_judge("red=0.058,green=0.949,decided=0.775,right=0.876,logloss=0.328")
    assert got == {"red": 0.058, "grn": 0.949, "dec": 0.775, "rgt": 0.876, "ll": 0.328}
    assert set(got) <= set(KEYS)


def test_the_short_keys_still_work():
    assert parse_judge("red=0.056,ll=0.319") == {"red": 0.056, "ll": 0.319}


def test_an_empty_spec_judges_nothing():
    assert parse_judge("") == {} and parse_judge(None) == {}


def test_an_unknown_figure_fails_immediately_and_names_the_valid_ones():
    with pytest.raises(SystemExit) as e:
        parse_judge("greenish=0.9")
    msg = str(e.value)
    assert "greenish" in msg and all(k in msg for k in KEYS)


def test_a_non_numeric_value_fails_immediately():
    with pytest.raises(SystemExit):
        parse_judge("red=quite-low")
