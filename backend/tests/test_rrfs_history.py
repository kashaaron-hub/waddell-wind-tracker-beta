from datetime import date

import pytest

import rrfs_history as R

IDX = """1:0:d=2026090100:DSWRF:surface:19-20 hour ave fcst:
2:100:d=2026090100:DSWRF:surface:20 hour fcst:
3:250:d=2026090100:MSLET:mean sea level:20 hour fcst:
4:400:d=2026090100:GUST:surface:20 hour fcst:"""


def test_hourly_averages_are_left_out_and_byte_ranges_are_right():
    assert R.records(IDX, 20) == [("DSWRF:surface", 100, 249), ("MSLET:mean sea level", 250, 399)]


def test_two_records_of_one_field_stop_the_read():
    with pytest.raises(ValueError):
        R.records(IDX + "\n5:500:d=2026090100:MSLET:mean sea level:20 hour fcst:", 20)


def test_only_runs_that_have_a_full_file_are_asked_for():
    j = R.jobs_for(date(2026, 9, 1), ["eve", "run9"])
    assert [(k, r.hour, f) for _, k, r, f in j] == [("eve", 0, f) for f in (20, 21, 22, 23)] + [("run9", 12, f) for f in (8, 9, 10, 11)]
    assert R.url(j[0][2], 20).endswith("rrfs.20260901/00/rrfs.t00z.2dfld.3km.f020.conus.grib2")
