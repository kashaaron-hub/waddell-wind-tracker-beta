"""The undecided-day instruction: generated, honest, and never defeatist.

User, 2026-12-20: "you already say that it's a coin flip so probably don't need to add more than
that, but just give them a clear direction of what to look out for to be able to make a final
decision."
"""
import json
import os
import re

import pytest

from waddell import engines, watch

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "waddell", "watch_item.json")


def art():
    with open(ART) as f:
        return json.load(f)


def test_every_number_in_the_sentences_comes_from_the_artifact():
    """The 2026-12-16 rule, applied here: no figure may be typed into a rider-facing string."""
    a = art()
    w, s = a["watch"], a["search"]
    allowed = {str(round(w["cut_mph"])), str(round(w["good_above_pct"])),
               str(round(w["good_below_pct"])), str(round(a["undecided_good_pct"])),
               str(a["undecided_days"]), str(min(a["seasons"])), str(max(a["seasons"]) % 100),
               str(s["space"]), str(s["perms"]), str(w["n"]),
               f"{w['auc']:.2f}".split(".")[1], f"{s['null_max_auc']:.2f}".split(".")[1],
               f"{w['auc']:.2f}", f"{s['null_max_auc']:.2f}", "0", "12"}
    for text in (watch.odds(), watch.line(), watch.detail()):
        for n in re.findall(r"\d+(?:\.\d+)?", text):
            assert n in allowed, f"{n!r} in {text!r} is not an artifact figure"


def test_the_undecided_odds_are_reported_as_measured_not_as_a_coin_flip():
    """219 of 975 days are undecided and 62.6% of them were good -- the red cutoff only drops 6%
    of good days, so the band is skewed good by construction. Calling it 50/50 undersells it."""
    a = art()
    assert a["undecided_good_pct"] > a["all_days_good_pct"] + 5
    line = watch.odds()
    assert "coin flip" in line.lower()          # names and corrects the assumption
    assert str(round(a["undecided_good_pct"])) in line


def test_the_instruction_names_an_observable_a_time_and_a_number():
    line = watch.line()
    a = art()["watch"]
    assert a["name"] in line
    assert str(round(a["cut_mph"])) in line and "mph" in line


def test_a_slow_noon_is_never_presented_as_a_reason_to_give_up():
    """Below the line is 48%, not zero -- and 53% of days not running by 11am still turn on.
    A flag that says 'don't bother' would cost exactly the days this app exists to catch."""
    line = watch.line().lower()
    assert "still open" in line
    assert not any(p in line for p in ("don't go", "stay home", "give up", "write it off", "not worth"))
    assert art()["watch"]["good_below_pct"] > 35


def test_nothing_is_shown_when_the_tell_did_not_beat_the_search_corrected_floor():
    """A winner chosen from 21 observable/time pairs must beat the BEST a search like that finds
    on shuffled labels. If it does not, the page says nothing rather than something shaky."""
    real = watch.WATCH
    try:
        watch.WATCH = {**real, "search": {**real["search"], "p": 0.4}}
        assert watch.line() is None
    finally:
        watch.WATCH = real
    assert art()["search"]["p"] < 0.05
    assert art()["watch"]["auc"] > art()["search"]["null_max_auc"]


def test_a_missing_artifact_leaves_the_page_working():
    real = watch.WATCH
    try:
        watch.WATCH = {}
        assert watch.odds() is None and watch.line() is None and watch.detail() is None
    finally:
        watch.WATCH = real


def test_the_instruction_rides_only_on_an_undecided_call():
    """It must not appear beside a green or a red -- there is nothing to resolve there."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                            "waddell", "engines.py")).read()
    assert 'if status == "orange":' in src
    i = src.index('if status == "orange":')
    assert "watch.line()" in src[i:i + 400]


def test_the_watch_block_does_not_change_the_call_itself():
    """Same rule as the strength readout: the decision must be byte-identical without it."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                            "waddell", "engines.py")).read()
    i = src.index('w2["watch_odds"]')
    block = src[i:src.index("\n", src.index('w2["watch_detail"]'))]
    for key in ("status", "chance_pct", "headline"):
        assert f'w2["{key}"]' not in block and f"update({key}" not in block
