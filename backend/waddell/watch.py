"""What to watch on an undecided day, and the number that moves it.

The user, 2026-12-20: "you already say that it's a coin flip so probably don't need to add more
than that, but just give them a clear direction of what to look out for to be able to make a
final decision."

So this is not another way of saying the odds. It names one observable, one clock time and one
threshold, measured on the days that are actually undecided. Every figure comes from
`watch_item.json` (written by `training/watch_item.py`); nothing here is typed, under the rule
that has `test_accuracy.py::test_no_single_season_figures_are_typed_into_the_page` behind it.

Two findings shape the wording and neither is optional:

  * **An undecided day is not a coin flip.** 219 of 975 days are left undecided out of fold and
    62.6% of them were good, against 49.6% overall -- the red cutoff is set to miss only 6% of
    good days, so the undecided band is skewed good by construction. Saying "50/50" would
    undersell these days by twelve points.
  * **The tell only works upward.** Above the line the day runs 7 times in 10; below it, 48% --
    which is not "go home", it is "still open", and it agrees with the standing finding that 53%
    of days not running by 11am still turn on later. The sentence must never tell a rider to
    give up on a slow noon.
"""
import json
import os

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watch_item.json")

try:
    with open(_PATH) as _f:
        WATCH = json.load(_f)
except (OSError, ValueError):            # a missing artifact must not take the page down
    WATCH = {}


def _clock(h):
    if h is None:
        return None
    hh, mm = int(h), int(round((float(h) - int(h)) * 60))
    if hh == 12 and mm == 0:
        return "noon"
    ap = "am" if hh < 12 else "pm"
    h12 = hh if 1 <= hh <= 12 else (hh - 12 if hh > 12 else 12)
    return f"{h12}{'' if mm == 0 else ':%02d' % mm}{ap}"


def odds():
    """'Days like this run about 3 in 5 (63% of 219 undecided days, 2021-26).'"""
    u = WATCH.get("undecided_good_pct")
    n = WATCH.get("undecided_days")
    if u is None or not n:
        return None
    s = WATCH.get("seasons") or []
    span = f", {min(s)}–{max(s) % 100:02d}" if s else ""
    return (f"Not a coin flip: days the model leaves undecided ran "
            f"{u:.0f}% of the time ({n} days{span}).")


def line():
    """The rider-facing instruction. None when the artifact is missing or did not clear its floor."""
    w = WATCH.get("watch") or {}
    srch = WATCH.get("search") or {}
    if not w.get("name") or w.get("cut_mph") is None:
        return None
    if srch.get("p") is None or srch["p"] >= 0.05:
        return None                      # did not beat the search-corrected floor: say nothing
    at = _clock(w.get("at"))
    above, below = w.get("good_above_pct"), w.get("good_below_pct")
    if at is None or above is None or below is None:
        return None
    return (f"What to watch: {w['name']} at {at}. "
            f"Over {w['cut_mph']:.0f} mph and it ran {above:.0f}% of the time; "
            f"under, {below:.0f}% — still open, so don't write the day off.")


def detail():
    """The honest small print, for the 'how do you know' expander."""
    w, s = WATCH.get("watch") or {}, WATCH.get("search") or {}
    if not w.get("auc") or not s.get("null_max_auc"):
        return None
    return (f"Chosen from {s['space']} observable/time pairs on {w['n']} undecided days, "
            f"threshold fitted on five seasons and scored on the sixth. "
            f"Separation {w['auc']:.2f} against a best-of-search noise ceiling of "
            f"{s['null_max_auc']:.2f} over {s['perms']} label shuffles.")
