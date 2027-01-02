"""The Week tab (owner, 2027-01-01): days 1 to 7, fetched once a day, and never able to break the 15-minute update."""
import json
import os
import re
import shutil
import subprocess
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from waddell import week as W

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
WF = open(os.path.join(ROOT, ".github", "workflows", "run_tracker.yml")).read()
PAGE = open(os.path.join(ROOT, "web", "index.html")).read()
JS = open(os.path.join(ROOT, "web", "week.js")).read()
CSS = open(os.path.join(ROOT, "web", "week.css")).read()


def at(h, d=10, m=7):
    return datetime(2026, m, d, h, tzinfo=timezone.utc)


def raw(nw_ms=8.0, ecmwf=True):
    """Steady northwest wind everywhere, in the shape the downloads give."""
    u, v = nw_ms * np.sin(np.radians(135)), nw_ms * np.cos(np.radians(135))
    ge, gf, ec = np.full((8, 12, 25, 45), 290.), np.full((8, 6, 33, 41), 290.), np.full((8, 9, 25, 45), 290.)
    for a, i, j in ((ge, 4, 5), (gf, 2, 3), (ec, 1, 2)):
        a[:, i], a[:, j] = u, v
    for a in (ge, gf, ec):
        a[:, 0] = 101500.
    sea = {(f, n): x for f, x in (("HTSGW", 1.5), ("PERPW", 12.), ("DIRPW", 290.)) for n in W.SEA}
    return {"ge": ge, "gf": gf, "ec": ec if ecmwf else None, "wave": {k: sea for k in range(1, 8)}}


def test_the_bundle_has_every_model_and_its_scores():
    B = W.bundle()
    assert set(B["models"]) == {(p, k, v) for p in ("summer", "winter") for k in range(1, 8) for v in ("full", "noaa")}
    for p in ("summer", "winter"):
        assert all(len(B["stats"][p][s]) == 7 for s in ("right", "green_right", "good_caught", "mph_err"))
    have = set(W.features(raw()["ge"], raw()["gf"], raw()["ec"], date(2026, 7, 10), 1))
    for (_, _, v), m in B["models"].items():
        assert set(m["columns"]) <= have
        assert set(m.get("good_columns", m["columns"])) <= have | {"k"}
        assert v == "full" or not any(c.startswith("e_") for c in m["columns"])


def test_wind_signs():
    got = raw(10.0)
    x = W.features(got["ge"], got["gf"], got["ec"], date(2026, 7, 10), 3)
    assert x["f_nw_wad"] == pytest.approx(22.4, abs=.1) and x["e_wad"] == pytest.approx(22.4, abs=.1)
    assert W.wind_from(got["gf"], 3) == 315


@pytest.mark.parametrize("ecmwf", [True, False])
def test_a_run_becomes_seven_days(monkeypatch, ecmwf):
    monkeypatch.setattr(W, "read", lambda run, e=True: raw(ecmwf=ecmwf))
    f = W.forecast(date(2026, 9, 28), at(20))
    assert [d["date"] for d in f["days"]] == [str(date(2026, 9, 28) + timedelta(days=k)) for k in range(1, 8)]
    assert [d["season"] for d in f["days"]] == ["summer"] * 2 + ["winter"] * 5
    assert all(0 <= d["chance_pct"] <= 100 and d["ecmwf"] is ecmwf and d["wind_mph"][0] >= 0 for d in f["days"])
    json.dumps(f)


def test_missing_noaa_wind_is_an_error_not_a_forecast(monkeypatch):
    bad = raw(); bad["gf"][4, 2] = np.nan
    monkeypatch.setattr(W, "read", lambda run, e=True: bad)
    with pytest.raises(RuntimeError):
        W.forecast(date(2026, 7, 10), at(20))


def test_no_waves_leaves_the_surf_out(monkeypatch):
    got = raw(); got["wave"] = {}
    monkeypatch.setattr(W, "read", lambda run, e=True: got)
    assert all("surf_ft" not in d for d in W.forecast(date(2026, 7, 10), at(20))["days"])


def live(monkeypatch, out):
    """out(run, hour) says whether that run is ready. Returns the runs fetched."""
    seen = []
    monkeypatch.setattr(W, "ready", lambda d, hour: out(d, hour))
    monkeypatch.setattr(W, "read", lambda run, e=True: seen.append((str(run), e)) or raw())
    return seen


def test_once_a_day_then_the_missing_days_then_nothing(monkeypatch, tmp_path):
    seen, p = live(monkeypatch, lambda d, h: "all"), str(tmp_path / "week.json")
    for _ in range(10):
        W.update(p, str(tmp_path / "h"), at(21))
    assert [s[0] for s in seen] == [f"2026-07-{d:02d}" for d in (10, 9, 8, 7, 6, 5, 4)]
    log = [json.loads(x) for x in open(tmp_path / "h" / "week-2026-07.jsonl")]
    assert len(log) == 7 and "filled_in" not in log[0] and all(x["filled_in"] for x in log[1:])
    b = W.block(p)
    assert b["run"].startswith("2026-07-10") and b["made"] == "2026-07-10T21:00:00Z" and len(b["past"]) == 6
    W.update(p, str(tmp_path / "h"), at(21, 11))
    assert W.block(p)["run"].startswith("2026-07-11") and len(W.load(p)["runs"]) == W.KEEP


def test_a_run_that_is_not_out_is_waited_for(monkeypatch, tmp_path):
    seen, p = live(monkeypatch, lambda d, h: None), str(tmp_path / "week.json")
    for _ in range(9):
        assert W.update(p, str(tmp_path / "h"), at(19)) is None
    assert not seen and W.block(p) is None
    assert W.todo(W.load(p), at(19)) == date(2026, 7, 10), "older days are given up on, today's never is"


def test_a_late_ecmwf_run_does_not_hold_up_the_day(monkeypatch):
    def get(u, span=None, tries=4):
        if "ecmwf" in u:
            raise W.Missing(u)
        return b"x"
    monkeypatch.setattr(W, "_get", get)
    assert W.ready("20260710", 20) is None and W.ready("20260710", W.NOAA_ONLY_AFTER) == "noaa"


def test_an_empty_restored_file_is_a_fresh_start(tmp_path):
    (tmp_path / "week.json").write_text("")           # what `git show` leaves before the first run
    assert W.load(str(tmp_path / "week.json")) == {"runs": []} and W.block(str(tmp_path / "week.json")) is None


def test_the_workflow_keeps_it_apart_from_the_tracker():
    i, j = WF.index("name: Week-ahead forecast"), WF.index("name: Run monitor")
    step = WF[i:j]
    assert i < j and "continue-on-error: true" in step and "timeout-minutes:" in step
    assert "origin/status:week.json > backend/public/week.json" in WF and "git add week.json" in WF


def test_the_page_has_the_tab_and_its_styles_stay_in_it():
    assert 'id="tabWeek"' in PAGE and re.search(r'id="week" role="tabpanel" aria-labelledby="tabWeek" hidden', PAGE)
    assert 'TAB = "week"' in PAGE
    for sel in re.findall(r"(?:^|\})\s*([^{}@/]+)\{", re.sub(r"/\*.*?\*/|@media[^{]+\{", "", CSS, flags=re.S)):
        assert all(x.strip().startswith(("#week", ".days button")) for x in sel.split(",")), sel
    assert not re.search(r"\b\d+(\.\d+)?\s*(mph|kt|knots)\b", re.sub(r"/\*.*?\*/|//[^\n]*", "", JS, flags=re.S))
    assert not re.search(r"\bit['’]s (on|off)\b", JS, re.I) and "https:" not in JS


def test_the_week_tab_gets_every_tide_it_needs():
    """`tides` holds two days, so the later cards were blank on the first live run (2027-01-01)."""
    eng = open(os.path.join(ROOT, "backend", "waddell", "engine.py")).read()
    assert 'out["tides_week"] = _all_tides' in eng and "fetch_tides(now_pt.date(), days=9)" in eng
    assert "tides(d, S.s.tides_week" in PAGE


NODE = shutil.which("node")
HELP = """const H={sp:v=>Math.round(v),u:()=>"mph",pt:()=>"NW",tides:()=>[],tideAt:()=>null,shiftDay:(d,n)=>{const t=new Date(d+"T12:00:00Z");t.setUTCDate(t.getUTCDate()+n);return t.toISOString().slice(0,10)},
TRI:"",scene:()=>"",ago:()=>"a while ago",ageMin:()=>AGE,timeOf:()=>"1:00 PM",narrow:false,ride:16.7,today:"2026-07-10",sunset:20,evening:EVE};const el={};WEEK.paint(el,S,H);console.log(el.innerHTML)"""


def draw(chances, age=60, eve=None, **day):
    b = W.bundle()
    days = [{"date": f"2026-07-{11 + i}", "chance_pct": p, "season": "summer", "wind_mph": [5, 15], "wind_deg": 300, "offshore_nw_mph": 9.0,
             "pressure_mb": 1.0, "inland_f": 90, "surf_ft": [3, 4], "swell_ft": 4.0, "swell_s": 12, "swell_deg": 290, **day} for i, p in enumerate(chances)]
    s = {"week": {"run": "2026-07-10 12Z", "made": "x", "days": days, "past": [], "trust": {"summer": b["stats"]["summer"]}, "needs": b["needs"]["summer"]} if chances else None}
    js = JS + f"\nconst S={json.dumps(s)},AGE={age},EVE={json.dumps(eve)};" + HELP
    return subprocess.run([NODE, "-e", js], capture_output=True, text=True, check=True).stdout


needs_node = pytest.mark.skipif(not NODE, reason="needs node")


@needs_node
def test_the_next_green_day_is_the_first_at_half_or_more():
    h = draw([10, 20, 49, 50, 90, 10, 10])
    assert "Best guess for the next green day" in h and ">Tue 14<" in h and "4 days out, 50% chance" in h


@needs_node
def test_no_green_day_is_said_plainly():
    assert "None in sight yet" in draw([10] * 7)


@needs_node
def test_old_and_missing_forecasts_say_so():
    assert "Today's has not arrived yet" in draw([60] * 7, age=40 * 60)
    for h in (draw([60] * 7, age=80 * 60), draw([])):
        assert "No week-ahead forecast right now" in h and "%" not in h


@needs_node
def test_south_storm_wind_and_big_surf_are_flagged_whatever_the_chance():
    h = draw([5] * 7, wind_deg=170, wind_mph=[15, 30], surf_ft=[8, 11])
    assert h.count("South storm wind, experts only") == 7 and h.count("Big surf, experts only") == 7


@needs_node
def test_tomorrow_follows_the_evening_call():
    h = draw([20] * 7, eve={"date": "2026-07-11", "chance": 85})
    assert "85%<small>" in h and "From tonight's Tomorrow call" in h


def test_the_day_out_reaches_the_summer_chance():
    """Summer models learn from neighbouring days out, so they must be told which day they are asked about (2027-01-02)."""
    B, got = W.bundle(), raw(4.0)
    assert all("k" in m["good_columns"] for (p, _, _), m in B["models"].items() if p == "summer")
    x = W.features(got["ge"], got["gf"], got["ec"], date(2026, 7, 10), 3)
    m = B["models"]["summer", 3, "full"]
    X = np.array([[{**x, "k": 3}[c] for c in m["good_columns"]]])
    assert W.predict(B, x, date(2026, 7, 13), 3)[0] == pytest.approx(np.mean([c.predict_proba(X)[0, 1] for c in m["good"]]))


def test_the_ai_model_joins_in_summer_and_its_absence_changes_nothing(monkeypatch):
    class Half:
        def predict_proba(self, X):
            return np.array([[.5, .5]] * len(X))
    monkeypatch.setattr(W, "_A", {3: {"good_columns": ["a_wad", "e_wad", "k"], "good": [Half()]}})
    assert W.with_aifs(.9, {"e_wad": 1.}, {"a_wad": 2.}, 3) == (.7, True)
    assert W.with_aifs(.9, {"e_wad": 1.}, None, 3) == (.9, False)
    assert W.with_aifs(.9, {"e_wad": float("nan")}, {"a_wad": 2.}, 3) == (.9, False)
    assert W.with_aifs(.9, {"e_wad": 1.}, {"a_wad": 2.}, 1) == (.9, False)      # one day out keeps the chance NDF-2's percentage was fitted on


def test_the_ai_bundle_covers_two_to_seven_days_out():
    assert sorted(W.ai_models()) == list(range(2, 8))
