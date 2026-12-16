"""The window bundle must be answerable by the live tracker, and must carry honest figures.

The bundle shipped before 2026-12-16 was built by a script that could not be run from the repo,
on the truth corrected on 2026-12-15, and its stored figures came from days it had trained on.
These tests pin the two properties that failure cost us: every column the bundle asks for has to
be a column the live path can actually produce, and every window has to say where its numbers
came from.
"""
import os
from datetime import date, datetime, timezone

import pytest

joblib = pytest.importorskip("joblib")

from waddell import nowcast as NC  # noqa: E402
from waddell import summer_ml as SM  # noqa: E402

BUNDLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "waddell", "summer_windows.joblib")
pytestmark = pytest.mark.skipif(not os.path.exists(BUNDLE), reason="no window bundle")


def _bundle():
    return joblib.load(BUNDLE)


def live_feature_names():
    """Every feature name the live path can hand _predict_call, from the code itself."""
    day = set(SM.features({}, date(2025, 7, 1), 12)) | set(SM.features({}, date(2025, 7, 1)))
    t = datetime(2025, 7, 1, 12, 30, tzinfo=timezone.utc)
    f, _ = NC.features({"buoys": {b: [] for b in NC.BUOYS},
                        "asos": {s: [] for s in NC.ASOS}}, t)
    now = {f"now_{k}" for k in f}
    for n in ("46042", "46026", "KHAF"):
        now |= {f"now_{n}_spd", f"now_{n}_nw", f"now_{n}_x", f"now_{n}_gsp", f"now_{n}_t",
                f"now_{n}_nw_m60", f"now_{n}_nwmax", f"now_{n}_nwmean"}
    for s in NC.ASOS:
        now |= {f"now_{s}_spd", f"now_{s}_nw", f"now_{s}_x", f"now_{s}_t"}
    for b in NC.BUOYS:
        now |= {f"now_{b}_spd", f"now_{b}_nw", f"now_{b}_x", f"now_{b}_gsp"}
    return day | now


def test_every_bundle_column_is_a_live_feature():
    have = live_feature_names()
    missing = {call: sorted(set(c["columns"]) - have) for call, c in _bundle()["calls"].items()}
    assert not any(missing.values()), f"bundle asks for features the tracker cannot produce: {missing}"


def test_windows_carry_held_out_figures():
    for call, c in _bundle()["calls"].items():
        for w, m in c["windows"].items():
            assert "held out" in m.get("test_kind", ""), f"{call}/{w} has no held-out figures"
            t = m["test"]
            assert t["days"] > 300 and 0 < t["red_miss"] < 20 and 80 < t["green_right"] <= 100
            # the tell for a model scored on its own training days
            assert t["decided"] < 99, f"{call}/{w} decided {t['decided']}% -- scored in sample?"


def test_cutoffs_are_ordered_and_eddy_line_is_not_looser():
    for call, c in _bundle()["calls"].items():
        for w, m in c["windows"].items():
            assert 0 <= m["red_below"] < m["green_from"] <= 1.01, f"{call}/{w} cutoffs crossed"
            assert m["red_below_eddy"] <= m["red_below"] + 1e-9, \
                f"{call}/{w} eddy red line is looser than the main one"
