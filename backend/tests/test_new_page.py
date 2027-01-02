"""The redesigned page (2026-12-29): current conditions on top, and nothing on it that is not data.

Owner, 2026-12-29: Waddell Wind focuses on current conditions, the forecast, rideable hours and wind
speeds; "It's on" belongs to Is It On. Anything without real data is hidden or says so.
"""
import json
import os
import re
import shutil
import subprocess

import pytest

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "web")
P = open(os.path.join(WEB, "index.html")).read()


def fn(name):
    i = P.index(f"function {name}(")
    return P[i:P.index("\n}", i) + 2]


def test_no_reading_is_typed_into_the_page():
    """The mockups carried sample numbers. None may come across: every speed shown has to be computed."""
    assert not re.search(r"\b\d+(\.\d+)?\s*(mph|kt|knots)\b", re.sub(r"/\*.*?\*/|//[^\n]*", "", P, flags=re.S))
    assert "sample" not in P.lower() and "SAMPLE" not in P


def test_is_it_on_wording_stays_on_the_other_site():
    assert not re.search(r"\bit['’]s (on|off)\b", P, re.I)


def test_nothing_is_loaded_from_another_site():
    css = open(os.path.join(WEB, "waddell.css")).read()
    for src in (P, css):
        for u in re.findall(r"""(?:src|href)=["'](https?:[^"']+)|url\(["']?(https?:[^)"']+)""", src):
            raise AssertionError(u)
    for f in re.findall(r"url\(['\"]?([\w.-]+)['\"]?\)", css):
        assert os.path.exists(os.path.join(WEB, f)), f


def test_the_surf_warning_is_above_the_wind():
    """Safety first, whatever the wind says."""
    assert P.index('id="alert"') < P.index('id="hero"')


def test_the_summer_estimate_never_leads_in_winter_nor_any_when_old():
    """It is trained on April to September wind, and a three hour old number is not 'right now'."""
    body = fn("lead")
    assert 'n.est_mph != null && (!winter() || n.trained_for === "winter")' in body
    assert body.index("> 180") < body.index("n.est_mph")


def test_a_nearby_sensor_is_never_the_big_number():
    """Checked 2026-12-29: Ano Nuevo showed rideable on 1 of the 21 mornings the Bluff was. A sensor may
    lend its direction to our estimate; its speed stays in the labelled sensor lists."""
    body = fn("lead")
    assert re.findall(r"[{,]\s*v:([^,}]+)", body) == ["null", "n.est_mph", "z.est_mph", "null", "mph(hit.wind_kt)"]
    assert "Forecast, not a live reading" in body
    assert "reads well below Waddell when it's windy" in P


NODE = shutil.which("node")


@pytest.mark.skipif(not NODE, reason="needs node")
@pytest.mark.parametrize("change,kept", [
    ({"tides": [{"time": None, "height_ft": 1}, {"time": "2026-07-15 11:24", "height_ft": 4.3}]}, ("tides", 1)),
    ({"swell": [{"name": "Point Reyes"}]}, ("swell", 0)),
    ({"surf_est": {"low_ft": 2}}, ("surf_est", None)),
    ({"now": {"est_mph": 20}}, ("now", None)),
    ({"models": {"m": {"checks": [None]}}}, None),
])
def test_a_record_without_its_number_is_dropped(change, kept):
    js = "const has = v => v != null;" + fn("tidy") + fn("usable") + f"console.log(JSON.stringify(usable({json.dumps(change)})))"
    out = json.loads(subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout)
    if kept is None:
        assert out["models"]["m"]["checks"] == []
    elif kept[1] is None:
        assert out[kept[0]] is None
    else:
        assert len(out[kept[0]]) == kept[1]
