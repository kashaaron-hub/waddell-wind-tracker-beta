"""The 925 mb direction-aloft candidate (queue item 18) must encode DIRECTION, not strength.

The whole point of the WindWhys lead is that N-NE aloft and NW aloft mean different things.
A single NW-axis projection -- which is what the 12-17 upper-level rejection and
`residual_test.wide()`'s "wind aloft" both use -- cannot tell those apart, so these tests fail
if the encoding ever collapses back to one number or starts carrying wind speed.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
from aloft_groups import GROUPS, aloft  # noqa: E402


def _dat(tmp_path, rows):
    for y in range(2021, 2027):
        pd.DataFrame(rows).assign(date=f"{y}-04-01").to_csv(tmp_path / f"{y}_hrrr_wide.csv",
                                                            index=False)
    return str(tmp_path)


def _row(u, v, point="waddell_off", level=925, valid="09:00", kind="anl9"):
    return {"kind": kind, "valid_pt": valid, "point": point, "level_mb": level,
            "u_kt": u, "v_kt": v}


def _one(tmp_path, name, rows):
    d = tmp_path / name
    d.mkdir()
    return aloft(_dat(d, rows))


def test_it_is_a_unit_vector_so_speed_cannot_leak_in(tmp_path):
    slow = _one(tmp_path, "slow", [_row(3.0, 3.0)])
    fast = _one(tmp_path, "fast", [_row(30.0, 30.0)])
    # Same direction, ten times the speed -> identical columns.
    assert np.allclose(slow[["dir925_sin", "dir925_cos"]].values,
                       fast[["dir925_sin", "dir925_cos"]].values)
    assert np.isclose(np.hypot(slow.dir925_sin[0], slow.dir925_cos[0]), 1.0)


def test_north_northeast_and_northwest_are_told_apart(tmp_path):
    out = {name: _one(tmp_path, name, [_row(u, v)]).iloc[0]
           for name, (u, v) in {"N": (0.0, 10.0), "NE": (7.07, 7.07),
                                "NW": (-7.07, 7.07)}.items()}
    pairs = [(out[a].dir925_sin, out[a].dir925_cos) for a in ("N", "NE", "NW")]
    assert len({(round(s, 3), round(c, 3)) for s, c in pairs}) == 3
    # And the thing a single NW projection gets wrong: N and NE are distinguishable here.
    assert not np.isclose(out["N"].dir925_sin, out["NE"].dir925_sin)


def test_only_the_9am_analysis_at_waddell_off_925_is_read(tmp_path):
    rows = [_row(0.0, 10.0),                              # the one we want
            _row(10.0, 0.0, valid="13:00", kind="run9"),  # a forecast hour
            _row(10.0, 0.0, level=850),                   # wrong level
            _row(10.0, 0.0, point="b46012")]              # wrong point
    got = _one(tmp_path, "mix", rows).iloc[0]
    assert np.isclose(got.dir925_sin, 0.0) and np.isclose(got.dir925_cos, 1.0)


def test_the_group_is_two_columns_and_no_more(tmp_path):
    assert GROUPS["dir925"] == ["dir925_sin", "dir925_cos"]
