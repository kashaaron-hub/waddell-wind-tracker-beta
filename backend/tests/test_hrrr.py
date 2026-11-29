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
