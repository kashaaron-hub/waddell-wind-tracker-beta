from hrrr_history import ranges_for, FIELDS

IDX = """1:0:d=2024060116:REFC:entire atmosphere:anl:
2:100:d=2024060116:MSLMA:mean sea level:anl:
3:250:d=2024060116:TMP:2 m above ground:anl:
4:400:d=2024060116:UGRD:10 m above ground:anl:
5:520:d=2024060116:VGRD:10 m above ground:anl:
6:640:d=2024060116:GUST:surface:anl:
"""


def test_ranges():
    r = ranges_for(IDX, FIELDS)
    assert [x[0] for x in r] == ["MSLMA:mean sea level", "TMP:2 m above ground", "UGRD:10 m above ground", "VGRD:10 m above ground"]
    assert r[0][1:] == (100, 249) and r[-1][1:] == (520, 639)


def test_lagged_jobs():
    from datetime import date
    from hrrr_history import day_jobs
    j = day_jobs(date(2025, 7, 1), lag=2)
    assert [x[1] for x in j] == ["anl9"] + ["run9"] * 4
    run = j[0][2]
    assert run.hour == 14 and [x[3] for x in j] == [2, 6, 7, 8, 9]   # 7am PDT run; valid 9am and 1-4pm
    assert len(day_jobs(date(2025, 7, 1))) == 9
