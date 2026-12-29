"""The veto layer is only judged fairly if the global knob is counted right (training/two_tier.py, 2026-12-29)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
import two_tier as T  # noqa: E402

MAR = np.array([.1, .2, .3, .4, .5, .6])
BAD = np.array([True, False, True, False, False, True])


def test_knob_counts_bad_greens_reached_on_the_way():
    assert T.knob_removed(MAR, BAD, 0) == 1      # .1 goes before any good green is lost
    assert T.knob_removed(MAR, BAD, 1) == 1      # the line stops at .2
    assert T.knob_removed(MAR, BAD, 2) == 2      # .1 and .3
    assert T.knob_removed(MAR, BAD, 3) == 2      # .6 sits above every good green


def test_a_gate_that_copies_the_knob_gains_nothing():
    for q in (.2, .4, .6):
        v = MAR <= np.quantile(MAR, q)
        assert int((v & BAD).sum()) - T.knob_removed(MAR, BAD, int((v & ~BAD).sum())) <= 1


def test_shipped_call_never_goes_green_on_an_eddy_morning():
    rng = np.random.default_rng(0); n = 240; yr = np.repeat([1, 2, 3, 4], n // 4); g = rng.integers(0, 2, n)

    def m():
        p = np.clip(g * .6 + rng.uniform(.05, .35, n), .01, .99)
        return p, {y: np.where(yr != y, p, np.nan) for y in np.unique(yr)}
    M = {k: m() for k in ("live", "forest all runs", "linear", "5am", "evening")}
    ed = rng.random(n) < .3; st = T.shipped(M, g, yr, ed)
    assert (st == "green").any() and not (st[ed] == "green").any()
