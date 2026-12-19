"""parse_ndbc_stdmet: the historical-stdmet reader that keeps pressure.

Queue item 12 is blocked on absolute pressure, which these files carry and the old
parse_ndbc() silently dropped. These pin the column mapping and the missing-value codes,
because getting the offsets wrong would quietly feed the model the air temperature as MSLP.
"""
from waddell.sources import parse_ndbc, parse_ndbc_stdmet

# Real NDBC historical layout: five time columns, 18 fields.
HEAD = ("#YY  MM DD hh mm WDIR WSPD GST  WVHT   DPD   APD MWD   PRES  ATMP  WTMP  DEWP  VIS  TIDE\n"
        "#yr  mo dy hr mn degT m/s  m/s     m   sec   sec degT   hPa  degC  degC  degC  nmi    ft\n")
ROW = "2024 06 15 17 00 320  8.0 10.0   2.1   9.0   6.5 310 1018.4  13.2  11.8   9.9 99.0 99.00\n"
MISSING_WIND = "2024 06 15 18 00 999 99.0 99.0  99.00 99.00 99.00 999 1017.9  13.0  11.7   9.8 99.0 99.00\n"


def test_pressure_and_temps_are_read_from_the_right_columns():
    r = parse_ndbc_stdmet(HEAD + ROW)[0]
    assert r["pressure_mb"] == 1018.4
    assert r["air_temp_c"] == 13.2
    assert r["water_temp_c"] == 11.8
    assert r["direction_deg"] == 320
    assert r["speed_kt"] == round(8.0 * 1.94384, 1)


def test_a_row_with_no_wind_still_yields_its_pressure():
    # parse_ndbc drops this row entirely; the barometer is the whole point of reading these.
    rows = parse_ndbc_stdmet(HEAD + MISSING_WIND)
    assert len(rows) == 1
    assert rows[0]["pressure_mb"] == 1017.9
    assert rows[0]["speed_kt"] is None
    assert rows[0]["direction_deg"] is None
    assert parse_ndbc(HEAD + MISSING_WIND) == []


def test_missing_codes_become_none_not_sentinels():
    row = "2024 06 15 19 00 320  8.0 99.0  99.00 99.00 99.00 999 9999.0 999.0 999.0 999.0 99.0 99.00\n"
    r = parse_ndbc_stdmet(HEAD + row)[0]
    assert r["pressure_mb"] is None and r["air_temp_c"] is None and r["water_temp_c"] is None
    assert r["gust_kt"] is None


def test_header_and_short_lines_are_skipped():
    assert parse_ndbc_stdmet(HEAD) == []
    assert parse_ndbc_stdmet(HEAD + "2024 06 15 20 00 320 8.0\n") == []


def test_rows_come_back_in_file_order():
    rows = parse_ndbc_stdmet(HEAD + ROW + MISSING_WIND)
    assert [r["observed_at"] for r in rows] == sorted(r["observed_at"] for r in rows)
