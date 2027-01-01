import marine_history as M


def read(s):
    w, g = M.RE_WIND.search(s), M.RE_GUST.search(s)
    return (w[1], w[2], w[3], g and g[1])


def test_every_wording_of_the_six_seasons_is_read():
    assert read("NW winds 15 to 25 knots with gusts up to 30 knots. Wind waves 5 to 7 ft.") == ("NW", "15", "25", "30")      # 2023
    assert read("NW wind 20 to 25 kt with gusts up to 35 kt. Seas 9 ft.") == ("NW", "20", "25", "35")                         # 2026
    assert read("SW winds around 5 kt. Wind waves 6 to 7 ft.") == ("SW", "5", None, None)
    assert read("SE winds up to 10 kt. Wind waves 4 to 5 ft.") == ("SE", "10", None, None)
