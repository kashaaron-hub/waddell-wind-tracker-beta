import gfs_dayahead as G


def test_blocks_become_rows_with_blanks_kept_and_night_dropped():
    b = {"time": ["2024-06-01T03:00", "2024-06-01T13:00"], "temperature_2m_previous_day1": [9.0, 14.0],
         "pressure_msl_previous_day1": [None, None]}
    r = G.rows_from(b, "sac", ["temperature_2m", "pressure_msl", "cloud_cover"])
    assert set(r) == {("2024-06-01T13:00", "sac")}
    assert r[("2024-06-01T13:00", "sac")] == {"temperature_2m": 14.0, "pressure_msl": None}


def test_refill_asks_only_for_what_is_missing(tmp_path):
    full = {(f"2024-{m:02d}-{d:02d}T{h:02d}:00", p): {"temperature_2m": 10.0}
            for m in range(4, 10) for d in range(1, 32) for h in range(9, 19) for p in G.POINTS}
    assert G.missing(full, 2024) == []
    gap = {k: v for k, v in full.items() if not (k[1] == "sac" and k[0].startswith("2024-06") and int(k[0][8:10]) > 15)}
    assert G.missing(gap, 2024) == [("sac", "2024-06-16", "2024-06-30")]


def test_earlier_file_reads_back_with_blanks(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("time_pt,point," + ",".join(G.FIELDS) + "\n2024-06-01T13:00,sac,30.5" + "," * 8 + "\n")
    r = G.read_rows(str(f))[("2024-06-01T13:00", "sac")]
    assert r["temperature_2m"] == 30.5 and r["pressure_msl"] is None
    assert G.read_rows(str(tmp_path / "none.csv")) == {}
