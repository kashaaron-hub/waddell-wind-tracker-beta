"""Generated per-check figures, for the sentences the page shows beside each check.

`check_figures.json` is written by `training/check_figures.py` from all six corrected seasons.
Nothing here is hand-written: every number these helpers return used to be a constant typed from
the 2026 tuning season, and each was still on the page a season later -- the same failure as the
`backtest_2026_may_aug` string fixed on 2026-12-14.

Every helper returns None when the figure is missing, and every caller must cope with that: a
missing figures file must leave the page working with the sentence dropped, never half-written.
"""
import json
import os

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_figures.json")

try:
    with open(_PATH) as _f:
        CHECKS = json.load(_f)
except (OSError, ValueError):            # a missing file must not take the page down
    CHECKS = {}

MONTH_NAME = {3: "March", 4: "April", 5: "May", 6: "June", 7: "July", 8: "August", 9: "September"}


def _seasons():
    s = CHECKS.get("seasons") or []
    return f"{min(s)}–{max(s) % 100:02d}" if s else None


def buoy_rule():
    """'right 74% of days, 2021-26' for the 9am buoy-46012 NW test."""
    b = CHECKS.get("buoy_nw") or {}
    if b.get("right_pct") is None:
        return None
    yrs = b.get("seasons") or []
    span = f"{min(yrs)}–{max(yrs) % 100:02d}" if yrs else ""
    gap = " (46012 offline 2023–25)" if len(yrs) < len(CHECKS.get("seasons") or yrs) else ""
    return f"9am rule: right {b['right_pct']:.0f}% of days, {span}{gap}"


def buoy_rule_sentence():
    b = CHECKS.get("buoy_nw") or {}
    if b.get("right_pct") is None:
        return ""
    return (f" Over {b['days']} days with that buoy reporting, the test alone called "
            f"{b['right_pct']:.0f}% of days right.")


def gradient_sentence():
    g = CHECKS.get("gradient") or {}
    if g.get("good_09_mb") is None or g.get("good_15_mb") is None:
        return ""
    return (f" On good days it averaged {g['good_09_mb']:.1f} mb at 9am and {g['good_15_mb']:.1f} mb "
            f"by 3pm (bad days {g['bad_09_mb']:.1f} and {g['bad_15_mb']:.1f}), so a low morning "
            "number isn't a deal-breaker on its own.")


def inversion_sentence():
    i = CHECKS.get("inversion") or {}
    if i.get("good_f") is None:
        return ""
    return (f" Good days averaged a weak one ({i['good_f']:+.0f}°F) and bad days a strong one "
            f"({i['bad_f']:+.0f}°F).")


def hmb_lead_sentence():
    h = CHECKS.get("hmb_lead") or {}
    if h.get("lead_hours") is None:
        return None
    hrs = h["lead_hours"]
    how = "about an hour" if hrs == 1 else f"about {hrs:g} hours" if hrs else "with no lead"
    span = _seasons()
    return (f"Half Moon Bay picking up from the NW: it leads the Bluff by {how}"
            + (f" ({span})." if span else "."))


def month_good_rate(month):
    """Good-day rate for a month as a fraction, or None."""
    m = ((CHECKS.get("season") or {}).get("month") or {}).get(str(int(month)))
    return None if not m or m.get("good_rate") is None else m["good_rate"] / 100.0


def month_sentence(month):
    r = month_good_rate(month)
    if r is None:
        return None
    span = _seasons()
    return (f"{r * 100:.0f}% of {MONTH_NAME.get(int(month), 'these')} days were good"
            + (f" ({span})" if span else ""))


def persistence():
    """(after a good day, after a bad day) as fractions, or (None, None)."""
    s = CHECKS.get("season") or {}
    a, b = s.get("after_good_pct"), s.get("after_bad_pct")
    return (None if a is None else a / 100.0, None if b is None else b / 100.0)


def persistence_sentence():
    a, b = persistence()
    if a is None or b is None:
        return None
    span = _seasons()
    return (f"good today → {a * 100:.0f}% next day; bad today → {b * 100:.0f}%"
            + (f" ({span})" if span else ""))
