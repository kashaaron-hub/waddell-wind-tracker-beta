"""Signs of the spin and reach features (training/eddy_track.py): a flipped sign would test the opposite idea."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
from eddy_track import reach, spin  # noqa: E402

LAT, LON = np.array([37., 37., 36., 36.]), np.array([-123., -122., -123., -122.])


def test_counter_clockwise_is_positive_and_a_steady_wind_has_none():
    x, y = LON - LON.mean(), LAT - LAT.mean()
    assert spin(LAT, LON, -y, x) > 0 > spin(LAT, LON, y, -x)
    assert abs(spin(LAT, LON, np.full(4, 9.), np.full(4, -9.))) < 1e-9
    assert np.isnan(spin(LAT, LON, np.array([np.nan, 1, 1, 1]), y))


def test_reach_is_where_the_southerly_gives_way():
    lat = [36.8, 37.0, 37.4]
    assert reach(lat, np.array([-5., 5., 9.])) == pytest.approx(36.9)
    assert reach(lat, np.array([5., -5., 9.])) == pytest.approx(36.7)     # already NW at the south end
    assert reach(lat, np.array([-5., -5., -1.])) == 37.4
