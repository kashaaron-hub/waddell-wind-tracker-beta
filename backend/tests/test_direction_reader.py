"""The direction reader's axis detection -- the part that decides what every degree means.

No image fixtures: the screenshots are 2 MB each and live on the truth branch. These pin
the geometry logic, which is where a wrong answer would be silent and would re-score six
seasons. The two control days are recorded in the module docstring and were reproduced
2026-12-20.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RD = _load("training/screenshots/direction/read_day.py", "read_day")


def _page(line_ys, width=1000, height=2000):
    """A white page with dark horizontal lines at the given y positions."""
    g = np.full((height, width), 255, dtype=int)
    for y in line_ys:
        g[y] = 0
    return g


def test_it_finds_the_evenly_spaced_five_and_ignores_page_chrome():
    # 100/225/350/475/600 is the axis; 20 and 1900 are page borders that must not win.
    g = _page([20, 100, 225, 350, 475, 600, 1900])
    assert RD.axis(RD.gridlines(g)) == (100.0, 600.0)


def test_a_line_drawn_three_pixels_thick_is_one_gridline():
    g = _page([100, 101, 102, 225, 226, 350, 475, 600])
    assert len(RD.gridlines(g)) == 5


def test_an_uneven_run_is_refused_rather_than_guessed():
    """Five lines that are not the direction axis must raise, not silently calibrate."""
    g = _page([100, 200, 340, 475, 600])
    try:
        RD.axis(RD.gridlines(g))
    except ValueError:
        return
    raise AssertionError("uneven gridlines were accepted")


def test_too_few_lines_is_refused():
    g = _page([100, 225, 350])
    try:
        RD.axis(RD.gridlines(g))
    except ValueError:
        return
    raise AssertionError("three gridlines were accepted as an axis")


def test_steady_reports_the_rideable_window_only():
    readings = [(h, 10.0) for h in np.arange(0, 9, 0.1)] + \
               [(h, 300.0) for h in np.arange(9, 19, 0.1)] + \
               [(h, 50.0) for h in np.arange(19, 24, 0.1)]
    s = RD.steady(readings)
    assert s["median"] == 300.0
    assert s["iqr"] == 0.0
    assert s["n"] == 100


def test_steady_uses_median_not_mean_so_north_does_not_read_as_south():
    """A mean of 350 and 10 is 180 -- due south, the one answer certainly wrong."""
    readings = [(10.0, 350.0), (11.0, 350.0), (12.0, 10.0), (13.0, 10.0), (14.0, 350.0)]
    assert RD.steady(readings)["median"] == 350.0
