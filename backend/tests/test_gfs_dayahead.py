import gfs_dayahead as G


def test_blocks_become_rows_with_blanks_kept_and_night_dropped():
    b = {"hourly": {"time": ["2024-06-01T03:00", "2024-06-01T13:00"], "temperature_2m_previous_day1": [9.0, 14.0],
                    "pressure_msl_previous_day1": [None, None]}}
    r = G.rows_from([b] * len(G.POINTS), ["temperature_2m", "pressure_msl", "cloud_cover"])
    assert set(r) == {("2024-06-01T13:00", p) for p in G.POINTS}
    assert r[("2024-06-01T13:00", "sac")] == {"temperature_2m": 14.0, "pressure_msl": None}
