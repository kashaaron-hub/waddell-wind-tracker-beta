"""Figures and baselines must describe the deployed model, and riders read mph (review, 2026-12-21)."""
import json, os, sys
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "training"))
W = os.path.join(ROOT, "backend", "waddell")
LIVE = joblib.load(os.path.join(W, "summer_ml.joblib"))["variants"]["base"]


def test_a_swapped_input_is_caught_even_when_the_count_is_right():
    from scoreboard import live_mismatch
    swapped = [c for c in LIVE["columns"] if c != "marine_layer_ft"] + ["dwp_n"]
    assert len(swapped) == len(LIVE["columns"])
    assert live_mismatch(swapped) == (["marine_layer_ft"], ["dwp_n"])
    assert live_mismatch(LIVE["columns"]) == ([], [])


def test_the_track_record_describes_the_deployed_model():
    d = json.load(open(os.path.join(W, "accuracy.json")))
    assert d["inputs"] == len(LIVE["columns"]) and d["l2"] == LIVE["l2"]


def test_every_view_converts_to_mph():
    for f in ("index.html", "previous.html", "classic.html"):
        assert "mphify(document.body)" in open(os.path.join(ROOT, "web", f)).read(), f


def test_before_sunset_the_persistence_check_says_yesterday():
    from waddell import models as M
    pt = ZoneInfo("America/Los_Angeles")
    label = lambda h: M.ndf1({}, {}, datetime(2026, 7, 15, h, 0, tzinfo=pt), True)["checks"][0]["label"]
    assert label(10).startswith("Yesterday") and label(21) == "Today's session"
