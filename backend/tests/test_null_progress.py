"""A long null run must report each seed as it finishes, not only at the end.

2026-12-27: two 12-seed nulls (queue item 17's `sns` and `se`) were started together on a
two-core container. Both were killed by their timeout after about two hours having printed
NOTHING but the "dropped candidate column" line -- every figure was assembled after the loop,
so nearly two hours of compute produced no evidence at all. Partial seeds are usable; silence
is not. These tests fail if the per-seed line or the early baseline line goes away.
"""
import io
import os
import sys
import contextlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
import null_check as N  # noqa: E402


def _fake_table(tmp_path, n=40):
    rs = np.random.RandomState(0)
    d = pd.DataFrame({"date": pd.date_range("2021-04-01", periods=n).strftime("%Y-%m-%d"),
                      "good": rs.randint(0, 2, n),
                      "x1": rs.normal(size=n), "cand": rs.normal(size=n)})
    p = tmp_path / "t.pkl"
    d.to_pickle(p)
    return str(p)


def _run(monkeypatch, table, seeds=3):
    """Drive main() with the scoring stubbed out: this test is about reporting, not skill."""
    monkeypatch.setattr(N.S, "base_features", lambda df, exclude=(): ["x1"])
    monkeypatch.setattr(N.S, "loyo", lambda df, cols: np.full(len(df), 0.5))
    monkeypatch.setattr(N.S, "loyo_cutoffs", lambda df, cols, miss, green: (0.4, 0.6))
    monkeypatch.setattr(N.S, "score", lambda *a, **k: {"red_miss": 0.05, "green_right": 0.94,
                                                      "decided": 0.9, "right": 0.91})
    monkeypatch.setattr(sys, "argv", ["null_check.py", "--table", table, "--seeds", str(seeds),
                                      "--cols", "1", "--drop", "cand", "--live-features"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        N.main()
    return buf.getvalue()


def test_every_seed_is_reported_as_it_finishes(monkeypatch, tmp_path):
    out = _run(monkeypatch, _fake_table(tmp_path), seeds=3)
    for i in (1, 2, 3):
        assert f"seed {i:2d}/3" in out, out


def test_the_baseline_is_printed_before_the_seeds_so_a_killed_run_still_shows_it(
        monkeypatch, tmp_path):
    out = _run(monkeypatch, _fake_table(tmp_path), seeds=2)
    lines = [l for l in out.splitlines() if l.strip()]
    base = next(i for i, l in enumerate(lines) if l.startswith("40 days,"))
    first_seed = next(i for i, l in enumerate(lines) if "seed  1/" in l)
    assert base < first_seed, out
