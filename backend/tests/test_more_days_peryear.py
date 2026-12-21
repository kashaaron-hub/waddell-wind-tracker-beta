"""The more-days harness must report per-year, and nested_hp must nest its own choice.

Both guards exist because of 2026-12-21: the +109-day result was quoted on overall figures
with no years_held column, and the regularisation that replaced it would be worthless if its
hyperparameter were picked by looking at the held-out year.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))


def _toy(n=240, seed=0):
    rng = np.random.default_rng(seed)
    years = np.repeat([2021, 2022, 2023, 2024], n // 4)
    x = rng.normal(size=n)
    good = (x + rng.normal(scale=0.5, size=n) > 0).astype(int)
    dates = [f"{y}-07-{(i % 28) + 1:02d}" for i, y in enumerate(years)]
    return pd.DataFrame({"date": dates, "year": years, "good": good,
                         "x": x, "z": rng.normal(size=n)})


def test_per_year_reports_one_row_per_held_out_year():
    from more_days import per_year
    df = _toy()
    good = df.good.values.astype(int)
    pr = np.clip(df.x.values / 6 + 0.5, 0.01, 0.99)
    out = per_year(pr, good, np.full(len(df), 0.2), np.full(len(df), 0.8),
                   df.year.values.astype(int))
    assert list(out.year) == [2021, 2022, 2023, 2024]
    assert {"red_miss", "green_right", "decided", "right", "log_loss"} <= set(out.columns)
    assert out.days.sum() == len(df)


def test_nested_hp_never_lets_a_year_choose_its_own_setting():
    """The outer year must not appear in the data the inner selection sees."""
    import nested_hp
    seen = []
    real = nested_hp.inner_loyo

    def spy(tr, cols, params):
        seen.append(set(tr.year.unique()))
        return real(tr, cols, params)

    nested_hp.inner_loyo = spy
    try:
        df = _toy()
        pr, red, grn, picks = nested_hp.run(df, ["x", "z"], 0.06, 0.94,
                                            grid=[1.0, 20.0], verbose=False)
    finally:
        nested_hp.inner_loyo = real
    assert set(picks) == {2021, 2022, 2023, 2024}
    # every inner selection ran on exactly three of the four years
    assert seen and all(len(s) == 3 for s in seen)
    assert len(pr) == len(df) and np.isfinite(pr).all()


def test_nested_hp_fixed_mode_pins_one_value():
    import nested_hp
    df = _toy()
    _, _, _, picks = nested_hp.run(df, ["x", "z"], 0.06, 0.94, fixed=7.5, verbose=False)
    assert set(picks.values()) == {7.5}
