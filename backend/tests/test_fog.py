import numpy as np
import netCDF4
from waddell import fog as FG

PROJ = {"semi_major_axis": 6378137.0, "semi_minor_axis": 6356752.31414, "perspective_point_height": 35786023.0,
        "longitude_of_projection_origin": -137.0}


def test_subpoint_is_origin():
    x, y = FG.latlon_to_xy(0.0, -137.0, PROJ)
    assert abs(x) < 1e-9 and abs(y) < 1e-9


def synth_file(coast_cloudy=True):
    """Tiny ACM-like file on the real GOES-18 fixed grid around Waddell (56 µrad ≈ 2 km pixels)."""
    xc, yc = FG.latlon_to_xy(37.05, -122.35, PROJ)
    xs = xc + (np.arange(80) - 40) * 56e-6
    ys = yc - (np.arange(80) - 40) * 56e-6
    bcm = np.zeros((80, 80), dtype="i1")
    if coast_cloudy:
        for r in range(80):
            for c in range(80):
                pass
        box = FG.REGIONS["coast"]
        for r, c in FG.region_pixels(xs, ys, PROJ, box):
            bcm[r, c] = 1
    for r, c in FG.region_pixels(xs, ys, PROJ, FG.REGIONS["offshore"]):
        bcm[r, c] = 1
    ds = netCDF4.Dataset("mem.nc", "w", memory=1024, format="NETCDF4")
    ds.createDimension("x", 80); ds.createDimension("y", 80)
    ds.createVariable("x", "f8", ("x",))[:] = xs
    ds.createVariable("y", "f8", ("y",))[:] = ys
    v = ds.createVariable("BCM", "i1", ("y", "x")); v[:] = bcm
    p = ds.createVariable("goes_imager_projection", "i4")
    for k, val in PROJ.items(): p.setncattr(k, val)
    ds.setncattr("time_coverage_start", "2026-07-01T17:00:00Z")
    return bytes(ds.close())


def test_fractions_and_interpretation():
    foggy = FG.cloud_fractions(synth_file(True))
    clear = FG.cloud_fractions(synth_file(False))
    assert foggy["coast"] == 1.0 and foggy["offshore"] == 1.0 and foggy["mbay"] == 0.0
    assert clear["coast"] == 0.0 and clear["offshore"] == 1.0
    series = [{"t": "08:00", **foggy}, {"t": "10:30", **clear}]
    out = FG.interpret(series)
    assert out["state"] == "clearing" and out["cleared_at"] == "10:30"
    assert FG.interpret([{"t": "09:00", **foggy}])["state"] == "fogged_in"


def test_grid_cells():
    g = FG.cloud_fractions(synth_file(True), grid=True)["grid"].split(";")
    assert len(g) == len(FG.GRID_LAT) * len(FG.GRID_LON)
    assert any(c not in ("", "0.0") for c in g)


def _coast(*pairs):
    return [{"t": t, "coast": c, "offshore": .9, "mbay": .2, "hills": 0} for t, c in pairs]


def test_a_one_frame_dropout_at_sunrise_is_not_the_clearing():
    s = _coast(("06:00", .96), ("06:30", .13), ("07:30", 1.0), ("10:30", .8), ("11:00", .1), ("11:30", .0))
    assert FG.interpret(s)["cleared_at"] == "11:00"


def test_fog_that_came_back_has_not_cleared():
    assert FG.interpret(_coast(("06:00", .96), ("06:30", .13), ("07:30", 1.0)))["cleared_at"] is None
