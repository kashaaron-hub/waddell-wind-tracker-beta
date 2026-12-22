"""What to watch on an undecided day, and the number that moves it.

The user, 2026-12-20: "you already say that it's a coin flip so probably don't need to add more
than that, but just give them a clear direction of what to look out for to be able to make a
final decision."

So this is not another way of saying the odds. It names one observable, one clock time and one
threshold, measured on the days that are actually undecided. Every figure comes from
`watch_item.json` (written by `training/watch_item.py`); nothing here is typed, under the rule
that has `test_accuracy.py::test_no_single_season_figures_are_typed_into_the_page` behind it.

**Since the 2026-12-22 retrains no number is shown, and the odds line changed.** The 9am model now
leaves 97 days undecided instead of 216, and 49.5% of them were good: a true coin flip, which odds()
says. No noon cut holds on them. The findings below are from the 12-20 measurement.

Two findings shape the wording and neither is optional:

  * **An undecided day is not a coin flip.** 219 of 975 days are left undecided out of fold and
    62.6% of them were good, against 49.6% overall -- the red cutoff is set to miss only 6% of
    good days, so the undecided band is skewed good by construction. Saying "50/50" would
    undersell these days by twelve points.
  * **The tell only works upward, and that is measured, not assumed.** A red counterpart was
    fitted (five seasons, "at most 35% of these days run") and scored on the held-out season:
    it delivered **57%**. A rider told to write off a slow noon would be walking away from days
    that run more often than not. **No low number is shown, and `target()` refuses to emit one.**
    Below the green number the rate is 48.6%, which agrees with the standing finding that 53% of
    days not running by 11am still turn on later.

**The live reading is deliberately not shown beside the target** (user, 2026-12-20). The target
is fitted on the real Bluff sensor, which has no free live feed; the app carries only an estimate
from the buoys, typically ~4 mph out -- a bigger error than the decision it would be informing.
Putting the two side by side would be mixing a measurement with a guess. The rider reads the
Bluff himself; this just tells him the number to look for.

**And the number is less clever than it looks:** rideable is 16.7 mph, so 14 mph at noon partly
says the day has nearly started already. Real and useful, but it is a tell, not a forecast.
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
    lead = "A true coin flip" if abs(u - 50) < 5 else "Not a coin flip"
    return (f"{lead}: days the model leaves undecided ran "
            f"{u:.0f}% of the time ({n} days{span}).")


def target():
    """The one number that settles an undecided day, for the page to show as a chip.

    None unless a green cut was found in every season AND it held on the seasons it was scored
    against. There is deliberately no red counterpart: see the module note.
    """
    g = ((WATCH.get("targets") or {}).get("green")) or {}
    w = WATCH.get("watch") or {}
    if not g.get("holds") or g.get("cut_mph") is None:
        return None
    if g.get("years_with_a_cut") != len(WATCH.get("seasons") or []):
        return None                      # a target some seasons could not find is not a target
    return {"mph": round(float(g["cut_mph"])), "at": _clock(w.get("at")),
            "note": "at or above, %d%% of these days ran" % round(float(g["good_pct"])),
            "what": w.get("name"), "above_pct": round(float(g["good_pct"])),
            "below_pct": (round(float(g["below_good_pct"])) if g.get("below_good_pct") else None)}


def line():
    """What to watch, and nothing else -- the numbers live on the chip. None if nothing cleared."""
    t = target()
    srch = WATCH.get("search") or {}
    if not t or srch.get("p") is None or srch["p"] >= 0.05:
        return None
    return f"What to watch: {t['what']} at {t['at']}."


def below():
    """The 'don't go home' clause. Never a reason to give up: see the module note."""
    t = target()
    if not t or t["below_pct"] is None:
        return None
    return f"Under it, {t['below_pct']}% — still open, so don't write the day off."


def detail():
    """The honest small print, for the 'how do you know' expander."""
    w, s = WATCH.get("watch") or {}, WATCH.get("search") or {}
    if not target() or not w.get("auc") or not s.get("null_max_auc"):
        return None                      # it explains the number; with no number there is nothing to explain
    return (f"Chosen from {s['space']} observable/time pairs on {w['n']} undecided days, "
            f"fitted on five seasons and scored on the sixth. Separation {w['auc']:.2f} against a "
            f"best-of-search noise ceiling of {s['null_max_auc']:.2f} over {s['perms']} label "
            f"shuffles. There is no matching low number: a cut fitted to mark these days off "
            f"delivered sessions anyway, so none is shown.")
