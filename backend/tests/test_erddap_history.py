"""The CeNCOOS exporter must clip the known speed spikes and must not invent rows.

Two faults are specifically guarded, both seen in the raw feed on 2026-12-27:
  * wind speeds of 146-154 m/s, which would poison any mean built on this station;
  * ERDDAP's "NaN" strings, which pandas reads as a value if they are left in place.
The percent-encoding of < and > is pinned too: a raw operator gets HTTP 500, not an error message,
so a regression there would look like a station with no data rather than a broken query.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import erddap_history as E  # noqa: E402

VARS = E.SETS["scwharf"][1]
HEAD = ",".join(["time"] + [v for v, _ in VARS])
UNITS = ",".join(["UTC"] + ["x" for _ in VARS])


def _line(t, speed, rest=""):
    pad = rest or ",".join("" for _ in VARS[1:])
    return f"{t},{speed},{pad}"


def test_spikes_are_blanked_and_the_row_is_kept():
    txt = "\n".join([HEAD, UNITS,
                     _line("2021-04-01T00:00:00Z", "6.2"),
                     _line("2021-04-01T01:00:00Z", "151.3")])
    rows = E.rows_from(txt, VARS)
    assert len(rows) == 2, "a spike must blank the speed, not drop the reading"
    assert rows[0][1] == "6.2"
    assert rows[1][1] == "", "151 m/s is not a wind reading at this coast"


def test_nan_becomes_blank():
    txt = "\n".join([HEAD, UNITS, _line("2021-04-01T00:00:00Z", "NaN")])
    assert E.rows_from(txt, VARS)[0][1] == ""


def test_empty_response_is_no_rows_not_an_error():
    assert E.rows_from("", VARS) == []


def test_comparison_operators_are_percent_encoded():
    import inspect
    src = inspect.getsource(E.fetch)
    assert "%3E=" in src and "%3C" in src, "ERDDAP answers HTTP 500 to a raw < or >"
    assert "&time>" not in src and "&time<" not in src


def test_oa2_is_documented_as_nowcast_only():
    assert "nowcast" in E.__doc__.lower() and "46012" in E.__doc__, (
        "OA2's year-determined gap is the confound this project has already been bitten by; "
        "the warning must stay next to the exporter")
