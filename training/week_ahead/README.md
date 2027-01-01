Week-ahead feasibility test, 2027-01-01. Results: project doc `week-ahead-2027-01-01.md`. Research only; nothing live imports this.

Run from one working folder, with the `truth` and `data` branches checked out (paths at the top of `table.py` and `afd.py`; needs `eccodes`):
`pull.py ge|gf <part> <parts>`, `pull_ec.py <part> <parts>` (set AWS=1 for 2023), `pull_nbm.py <part> <parts>`, then `table.py`, `ev.py`, and the rest.
