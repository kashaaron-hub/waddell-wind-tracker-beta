"""The null floor must be measured on a table that does not hold the candidate.

2026-12-17: the 975 mb candidate's null was first run on the candidate's own table,
so null_check's "baseline" row silently became the candidate (greens right 0.9487,
log loss 0.3918 -- the candidate's figures to four places). A floor measured that way
compares candidate+noise against candidate and can only ever say "no gain".
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
NULL = ROOT / "training" / "null_check.py"


def test_null_check_exposes_a_drop_flag():
    src = NULL.read_text()
    assert '"--drop"' in src, "null_check must let the caller remove the candidate columns"


def test_drop_rejects_columns_the_table_does_not_have(tmp_path):
    t = tmp_path / "t.pkl"
    pd.DataFrame({"date": pd.to_datetime(["2021-08-01"]), "year": [2021],
                  "good": [1], "x": [1.0]}).to_pickle(t)
    r = subprocess.run([sys.executable, str(NULL), "--table", str(t),
                        "--drop", "not_a_column", "--seeds", "1"],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "does not have" in (r.stdout + r.stderr)


@pytest.mark.parametrize("flag", ["--cols", "--seeds"])
def test_column_matching_flags_still_present(flag):
    assert f'"{flag}"' in NULL.read_text()
