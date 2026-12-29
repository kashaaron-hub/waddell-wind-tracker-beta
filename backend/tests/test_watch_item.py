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

HERE = os.path.dirname(os.path.abspath(__file__))
SHIPPED = os.path.join(HERE, "..", "waddell", "watch_item.json")
# The wording is tested on a measurement whose target HELD (2026-12-21), because the shipped one may
# not, and then the module correctly says less. The shipped file has its own test below.
ART = os.path.join(HERE, "fixtures", "watch_item_holds.json")


@pytest.fixture(autouse=True)
def _holding_artifact(monkeypatch):
    monkeypatch.setattr(watch, "WATCH", art())


def test_the_shipped_artifact_shows_only_what_it_earned(monkeypatch):
    with open(SHIPPED) as f:
        a = json.load(f)
    monkeypatch.setattr(watch, "WATCH", a)
    assert not (a["targets"]["red"] or {}).get("holds")
    assert watch.odds().startswith("A true coin flip" if abs(a["undecided_good_pct"] - 50) < 5 else "Not a coin flip")
    if not (a["targets"]["green"] or {}).get("holds"):
        assert [watch.target(), watch.line(), watch.below(), watch.detail()] == [None] * 4
    else:
        assert a["search"]["p"] < 0.05 and a["watch"]["auc"] > a["search"]["null_max_auc"]


WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "web")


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
               str(round(a["targets"]["green"]["cut_mph"])),
               str(round(a["targets"]["green"]["good_pct"])),
               str(round(a["targets"]["green"]["below_good_pct"])),
               f"{w['auc']:.2f}".split(".")[1], f"{s['null_max_auc']:.2f}".split(".")[1],
               f"{w['auc']:.2f}", f"{s['null_max_auc']:.2f}", "0", "12"}
    for text in (watch.odds(), watch.line(), watch.detail(), watch.below(),
                 watch.target()["note"]):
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
    line, t = watch.line(), watch.target()
    assert art()["watch"]["name"] in line and t["at"] in line
    assert str(t["mph"]) in f"{t['mph']} mph" and str(t["above_pct"]) in t["note"]
    # each element says one thing: the number lives on the chip, not in the sentence too
    assert str(t["mph"]) not in line


def _speeds(text):
    """Every quantity this string presents to a rider AS A SPEED."""
    return {float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\s*mph", text)}


def test_there_is_no_red_number_because_the_measured_one_did_not_hold():
    """Fitted on five seasons at 'at most 35% of these days run' and scored on the sixth, the low
    cut delivered 57%. A rider told to write off a slow noon would be walking away from days that
    run more often than not. Nothing may surface it.

    Checks speeds, not bare digits. The 2026-12-21 retrain moved the rejected cut from 5.2 to
    5.8 mph and a bare `"6" not in text` then failed on the "0.67" inside the noise ceiling --
    a false alarm that would have been "fixed" by weakening the guard. What must never reach a
    rider is the cut presented as a SPEED, so that is what is asserted.
    """
    red = art()["targets"]["red"]
    assert red["holds"] is False and red["good_pct"] > art()["targets"]["red_target_pct"]
    cut = red["cut_mph"]
    t = watch.target()
    for text in (watch.line(), watch.detail(), watch.below(), t["note"]):
        shown = _speeds(text)
        assert cut not in shown and float(round(cut)) not in shown, (cut, shown, text)
    # the chip carries a number with no "mph" beside it, so check it on its own
    assert float(t["mph"]) != float(round(cut)) and float(t["mph"]) != cut
    assert "no matching low number" in watch.detail()


def test_the_red_guard_would_catch_the_cut_if_it_were_ever_surfaced():
    """The guard above must be able to fail -- a test that cannot fail guards nothing."""
    cut = art()["targets"]["red"]["cut_mph"]
    leaked = f"Below {cut} mph, write the day off."
    assert cut in _speeds(leaked)
    assert _speeds("separation 0.74 against a ceiling of 0.67") == set()


def test_the_target_is_withheld_unless_it_held_out_in_every_season():
    real = watch.WATCH
    try:
        g = real["targets"]["green"]
        watch.WATCH = {**real, "targets": {**real["targets"], "green": {**g, "holds": False}}}
        assert watch.target() is None and watch.line() is None and watch.below() is None
        watch.WATCH = {**real,
                       "targets": {**real["targets"], "green": {**g, "years_with_a_cut": 4}}}
        assert watch.target() is None
    finally:
        watch.WATCH = real
    assert watch.target() is not None


def test_no_live_reading_is_ever_put_beside_the_target():
    """The target is fitted on the real Bluff sensor, which has no free live feed; the app only
    has a buoy-derived estimate typically ~4 mph out -- a bigger error than the decision. The two
    must never be shown together (user, 2026-12-20)."""
    t = watch.target()
    assert set(t) == {"mph", "at", "note", "what", "above_pct", "below_pct"}
    # The watch block moved into web/blocks.js on 2026-12-21 so every view renders the same one.
    blocks = open(os.path.join(WEB, "blocks.js")).read()
    i = blocks.index("m.watch_target")
    block = blocks[i:i + 700]
    for forbidden in ("bluff_estimate", "m.now", "nowcast", "rideable_pct"):
        assert forbidden not in block, f"{forbidden} rendered beside the target"


def test_only_one_view_implements_the_watch_block():
    """The reason blocks.js exists. `index.html` and `next.html` each re-implemented the cards, so
    the nowcast panel, the track record and this watch block reached ONE view only -- drift, not a
    decision. If a view ever grows its own copy, the guard above stops covering it and a live
    reading could reappear beside the target in the view nobody tested."""
    import glob
    offenders = [os.path.basename(f) for f in glob.glob(os.path.join(WEB, "*.html"))
                 if "m.watch_target" in open(f).read()]
    assert offenders == [], f"{offenders} re-implement the watch block; render it from blocks.js"


def test_every_view_renders_the_shared_blocks():
    """A view must paint the shared cards, or a feature shipped once silently misses it."""
    import glob
    for f in sorted(glob.glob(os.path.join(WEB, "*.html"))):
        page = open(f).read()
        if "blocks.js" not in page:
            continue                      # not a rider view
        if os.path.basename(f) != "index.html":     # draws its own cards since 2026-12-29: test_new_page.py
            assert "WB.mount(" in page, f"{os.path.basename(f)} loads blocks.js but never mounts"
            assert "WB.paint(" in page, f"{os.path.basename(f)} mounts blocks but never paints"
        assert "WB.watch(" in page, f"{os.path.basename(f)} never renders the watch block"


def test_a_slow_noon_is_never_presented_as_a_reason_to_give_up():
    """Below the line is 48%, not zero -- and 53% of days not running by 11am still turn on.
    A flag that says 'don't bother' would cost exactly the days this app exists to catch."""
    line = (watch.below() or "").lower()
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
        assert all(f() is None for f in (watch.odds, watch.line, watch.detail,
                                          watch.below, watch.target))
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
