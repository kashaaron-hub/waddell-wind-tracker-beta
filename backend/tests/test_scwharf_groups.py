"""The Santa Cruz wharf candidate must read `wind_from_direction` the way the station reports it.

The station publishes the direction the wind blows FROM. If that sign is ever flipped, a southerly
-- the Ano Nuevo eddy signature, and the whole reason to want this station -- would be recorded as
a northerly, and the candidate would be tested with its hypothesis inverted while still looking
sane. These tests pin the convention and the unit conversion.
"""
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
import scwharf_groups as SW  # noqa: E402


def _csv(tmp_path, rows, year=2021):
    p = tmp_path / f"{year}_scwharf.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(tmp_path)


def _row(t, speed_ms, direction):
    return {"observed_at": t, "speed_ms": speed_ms, "direction_deg": direction,
            "gust_ms": "", "pressure_mb": "", "air_temp_c": "", "humidity_pct": "",
            "solar_wm2": ""}


def test_southerly_gives_a_northward_v_and_sets_the_flag(tmp_path):
    # 9am PDT on 2021-06-01 is 16:00Z. 180 deg = blowing FROM the south, so v (northward) > 0.
    dat = _csv(tmp_path, [_row("2021-06-01T16:00:00Z", 6.0, 180.0)])
    c = SW.columns([2021], dat).set_index("date").loc["2021-06-01"]
    assert c.scw_v > 0, "a southerly must give a northward component"
    assert abs(c.scw_u) < 0.01
    assert c.scw_south == 1.0


def test_northwesterly_gives_the_shape_the_coast_actually_blows(tmp_path):
    dat = _csv(tmp_path, [_row("2021-06-01T16:00:00Z", 6.0, 315.0)])
    c = SW.columns([2021], dat).set_index("date").loc["2021-06-01"]
    assert c.scw_u > 0 and c.scw_v < 0, "NW wind blows toward the south-east"
    assert c.scw_south == 0.0


def test_speed_is_converted_to_knots_like_every_other_station(tmp_path):
    dat = _csv(tmp_path, [_row("2021-06-01T16:00:00Z", 10.0, 270.0)])
    c = SW.columns([2021], dat).set_index("date").loc["2021-06-01"]
    assert math.isclose(c.scw_spd, 10.0 * SW.MS_TO_KT, rel_tol=1e-6)
    assert math.isclose(math.hypot(c.scw_u, c.scw_v), 10.0 * SW.MS_TO_KT, rel_tol=1e-6)


def test_a_stale_reading_is_not_used(tmp_path):
    # Three hours before 9am: older than the 90-minute window every station shares.
    dat = _csv(tmp_path, [_row("2021-06-01T13:00:00Z", 6.0, 180.0)])
    c = SW.columns([2021], dat).set_index("date").loc["2021-06-01"]
    assert pd.isna(c.scw_u) and pd.isna(c.scw_spd)


def test_groups_stay_two_columns_each():
    assert all(len(v) == 2 for v in SW.GROUPS.values()), (
        "column count is itself a penalty; a wharf group wider than two needs a reason")
