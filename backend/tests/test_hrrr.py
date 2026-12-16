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


# ---------------------------------------------------------------- pressure levels (queue item 9)
PRS_IDX = """1:0:d=2024060116:HGT:500 mb:anl:
2:100:d=2024060116:TMP:500 mb:anl:
3:200:d=2024060116:UGRD:500 mb:anl:
4:300:d=2024060116:VGRD:500 mb:anl:
5:400:d=2024060116:HGT:700 mb:anl:
6:500:d=2024060116:UGRD:700 mb:anl:
7:600:d=2024060116:VGRD:700 mb:anl:
8:700:d=2024060116:TMP:700 mb:anl:
9:800:d=2024060116:HGT:850 mb:anl:
10:900:d=2024060116:UGRD:850 mb:anl:
11:1000:d=2024060116:VGRD:850 mb:anl:
12:1100:d=2024060116:TMP:850 mb:anl:
13:1200:d=2024060116:UGRD:925 mb:anl:
14:1300:d=2024060116:VGRD:925 mb:anl:
15:1400:d=2024060116:HGT:925 mb:anl:
16:1500:d=2024060116:TMP:925 mb:anl:
17:1600:d=2024060116:RH:925 mb:anl:
"""


def test_pressure_level_ranges_pick_every_level_and_nothing_else():
    from hrrr_history import LEVELS, PRS_FIELDS, ranges_for
    present = [mb for mb in LEVELS if f":{mb} mb:" in PRS_IDX]
    r = ranges_for(PRS_IDX, PRS_FIELDS)
    assert len(r) == 4 * len(present), "four fields at each level the index holds"
    assert all("mb" in x[0] for x in r)
    assert not any(x[0].startswith("RH") for x in r)        # not asked for, not downloaded
    assert r[0][1:] == (0, 99) and r[-1][1:] == (1500, 1599)


def test_pressure_level_rows_keep_the_levels_apart():
    from datetime import datetime, timezone
    from hrrr_history import LEVELS, POINTS, prs_rows_for
    # 10 kt per level, rising with height; keyed (shortName, level) as decode() keys them
    vals = {}
    for i, mb in enumerate(sorted(LEVELS, reverse=True)):
        # a wind FROM the NW blows toward the SE: u east-positive, v north-negative
        vals[("u", mb)] = {p: 5.0 * (i + 1) for p in POINTS}
        vals[("v", mb)] = {p: -5.0 * (i + 1) for p in POINTS}
        vals[("gh", mb)] = {p: 1000.0 * (i + 1) for p in POINTS}
        vals[("t", mb)] = {p: 273.15 for p in POINTS}
    rows = prs_rows_for(vals, "2026-07-01", "anl9", datetime(2026, 7, 1, 16, tzinfo=timezone.utc))
    assert len(rows) == len(POINTS) * len(LEVELS)
    w = sorted((r for r in rows if r["point"] == "waddell"), key=lambda r: -r["level_mb"])
    assert [r["level_mb"] for r in w] == sorted(LEVELS, reverse=True)
    assert [r["spd_kt"] for r in w] == sorted(r["spd_kt"] for r in w), "speed must rise with height"
    assert all(280 <= r["dir_deg"] <= 320 for r in w), "a NW-ish wind must read NW-ish"
    assert [r["hgt_m"] for r in w] == [1000 * (i + 1) for i in range(len(LEVELS))]
    assert w[0]["t_f"] == 32.0


def test_surface_and_level_jobs_are_tagged():
    from datetime import date
    from hrrr_history import day_jobs
    assert all(len(j) == 4 for j in day_jobs(date(2025, 7, 1)))     # the --levels flag is appended in main
