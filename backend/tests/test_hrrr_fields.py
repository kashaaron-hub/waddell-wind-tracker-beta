"""The extra HRRR fields, the strictness that guards them, and the registry.

The probe (hrrr_fields.py, run in Actions 2026-12-22) verified these against a real .idx. These
tests pin what it found so a future edit cannot quietly reintroduce the failure it caught.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import hrrr_fields as HF  # noqa: E402
import hrrr_history as HR  # noqa: E402

IDX = "\n".join([
    "1:0:d=2026122000:UGRD:10 m above ground:14 hour fcst:",
    "2:100:d=2026122000:VGRD:10 m above ground:14 hour fcst:",
    "3:200:d=2026122000:MSLMA:mean sea level:14 hour fcst:",
    "4:300:d=2026122000:TMP:2 m above ground:14 hour fcst:",
    "5:400:d=2026122000:HPBL:surface:14 hour fcst:",
    "6:500:d=2026122000:APCP:surface:0-14 hour acc:",
    "7:600:d=2026122000:APCP:surface:13-14 hour acc:",
    "8:700:d=2026122000:TCDC:entire atmosphere:14 hour fcst:",
])


def test_ranges_for_refuses_an_ambiguous_field():
    """APCP names two records. It used to fetch BOTH, and decode -- keyed by shortName -- kept
    whichever came last, giving a column that looked like rainfall and sometimes was not."""
    with pytest.raises(ValueError, match="ambiguous"):
        HR.ranges_for(IDX, ["APCP:surface"])


def test_a_missing_field_is_blank_rather_than_an_error():
    """Deliberate asymmetry. A missing field yields no range, so the column is blank and visible;
    the pressure-level path has always relied on that to tolerate a run short of a level. Only
    AMBIGUITY raises, because that is the case that returns the WRONG quantity instead of none."""
    assert HR.ranges_for(IDX, ["NOSUCH:surface"]) == []
    assert len(HR.ranges_for(IDX, ["HPBL:surface", "NOSUCH:surface"])) == 1


def test_ranges_for_still_resolves_the_production_fields():
    got = HR.ranges_for(IDX, HR.FIELDS)
    assert [n for n, _, _ in got] == HR.FIELDS
    assert got[0][1] == 0 and got[0][2] == 99


def test_apcp_is_blocked_with_a_reason():
    """It must not come back from a field-name table without the disambiguation it needs."""
    assert "APCP:surface" in HF.BLOCKED
    assert "APCP:surface" not in HF.all_candidates()
    assert HF.BLOCKED["APCP:surface"]


def test_every_candidate_carries_its_verified_decode_key():
    """The shortName is what the probe OBSERVED, not what a field name suggests: HPBL decodes to
    'blh' and DSWRF to 'sdswrf', neither of which is guessable from the .idx string."""
    keys = HF.decode_keys()
    assert keys["HPBL:surface"] == "blh"
    assert keys["DSWRF:surface"] == "sdswrf"
    assert keys["RH:2 m above ground"] == "2r"
    assert keys["TCDC:entire atmosphere"] == "tcc"
    assert set(keys) == set(HF.all_candidates())


def test_every_decode_key_has_a_column_and_a_converter():
    missing = set(HF.decode_keys().values()) - set(HR.EXTRA_COLS)
    assert not missing, f"fields fetched but never turned into a column: {missing}"


def test_extra_fields_are_opt_in():
    """The live tracker keeps fetching four fields. Tripling the bytes on every 15-minute run to
    carry untested columns would be paying an idea's cost before it earns it."""
    assert len(HR.FIELDS) == 4
    assert set(HR.extra_fields()) == set(HF.all_candidates())


def test_extra_row_is_present_and_null_when_nothing_was_fetched():
    """The CSV schema must not change with --extra, or two exports cannot be compared."""
    row = HR.extra_row({}, "waddell")
    assert set(row) == {c for c, _ in HR.EXTRA_COLS.values()}
    assert all(v is None for v in row.values())


def test_unit_conversions():
    row = HR.extra_row({"blh": {"w": 300.0}, "gust": {"w": 9.0}, "vis": {"w": 16093.4},
                        "sp": {"w": 101300.0}, "2d": {"w": 290.0}}, "w")
    assert row["pbl_ft"] == 984           # metres -> feet, same unit as marine_layer_ft
    assert row["gust_kt"] == 17.5
    assert row["vis_mi"] == 10.0
    assert row["psfc_mb"] == 1013.0
    assert row["dewp_f"] == 62.3


# ---------------------------------------------------------------- registry
REG = os.path.join(os.path.dirname(__file__), "..", "waddell", "registry.json")


def reg():
    return json.load(open(REG))


def test_registry_parses_and_covers_every_candidate_group():
    d = reg()
    ids = {i["id"] for i in d["inputs"]}
    for group in HF.CANDIDATES:
        assert f"hrrr_{group}" in ids, f"candidate group {group} is not in the registry"


def test_registry_substitution_rule_is_explicit_and_legal():
    """'union' means a backup may enter the SAME column, which is only safe for a spatially smooth
    field. The 12-20 offshore-SST result is why: a union of two buoys was substantially a
    buoy-identity indicator, and buoy identity encodes the year."""
    smooth_ok = {"hrrr_mslp", "hrrr_psfc", "asos_inland_temps"}
    for i in reg()["inputs"]:
        assert i["substitution"] in ("union", "separate"), i["id"]
        if i["substitution"] == "union":
            assert i["id"] in smooth_ok, f"{i['id']} claims union but is not a smooth field"


def test_registry_records_the_hrrr_dependency_risk():
    """NDF-2 is 100% HRRR and HRRR is listed as discontinuing. If that note ever disappears without
    the risk being resolved, this test should fail rather than the fact being forgotten."""
    w = next(i for i in reg()["inputs"] if i["id"] == "hrrr_wind")
    assert "RRFS" in w.get("risk", "")
