"""Does a candidate help on the DAYS WE GET WRONG, even when it does nothing on average?

The user's question, 2026-12-20: "could they still be helpful on certain days even though they
sometimes find no new information ... could there be extreme edge cases where they actually
predict new and important information".

The aggregate scoreboard cannot answer this, and the arithmetic says why. There are ~487 good
days in the 975, so one recovered missed-good day moves red miss by 0.21 points, while the
one-column null floor is +-0.4 points wide. **A candidate that recovers one, two or three of the
30 missed good days is invisible to the scoreboard by construction.** Recovering ten would show.
So "inside the null" means "did not fix ten days", not "did not fix any".

This script asks the question directly, on the hard days only:

  1. Of the baseline's missed good days and wrong greens, how many does the candidate get right?
  2. How many NEW errors does it create on days the baseline got right?
  3. Is the net better than what the same number of RANDOM columns achieves?

(3) is the whole point and is not optional. With 30 missed goods, any extra column reshuffles
which days fall either side of the cutoff, so "the candidate fixed 5 of them" is a number a
column of noise also produces. This is the 2026-12-17 subset-floor rule -- on a small subset the
floor is far wider than on the full season -- applied to the subset that actually matters.

Folds are leave-one-year-out throughout (2026-12-19 rule: random folds leak weather
autocorrelation between neighbouring days and inflated the last subset AUC by ten points).

    python training/subset_value.py --table /tmp/ml/nph.pkl \
        --candidate nph_mslp,nph_grad,nph_tend24 --live-features --seeds 12
"""
import argparse

import numpy as np
import pandas as pd

from scoreboard import BAND, NOT_LIVE, base_features, loyo, loyo_cutoffs


def calls(df, cols, miss, green):
    """Out-of-fold probability plus the red/green call, cutoffs nested inside the training years."""
    pr = loyo(df, cols)
    red, grn = loyo_cutoffs(df, cols, miss, green)
    return pr, (pr < red), (pr >= grn)


def hard_day_ledger(good, base_red, base_grn, new_red, new_grn):
    """What a candidate does to the days the baseline got wrong -- and to the ones it got right."""
    missed = base_red & (good == 1)             # good day called red
    wrong = base_grn & (good == 0)              # bad day called green
    fixed_missed = missed & ~new_red            # no longer called red
    fixed_wrong = wrong & ~new_grn              # no longer called green
    # new damage: days the baseline called correctly that the candidate now gets wrong
    new_missed = (~base_red) & new_red & (good == 1)
    new_wrong = (~base_grn) & new_grn & (good == 0)
    return {"missed": int(missed.sum()), "wrong": int(wrong.sum()),
            "fixed_missed": int(fixed_missed.sum()), "fixed_wrong": int(fixed_wrong.sum()),
            "new_missed": int(new_missed.sum()), "new_wrong": int(new_wrong.sum()),
            "net_missed": int(fixed_missed.sum() - new_missed.sum()),
            "net_wrong": int(fixed_wrong.sum() - new_wrong.sum()),
            "net": int(fixed_missed.sum() + fixed_wrong.sum()
                       - new_missed.sum() - new_wrong.sum())}


def verdict_notes(led, outside):
    """Notes that qualify an OUTSIDE verdict. Returns a list of lines; the verdict never changes.

    A candidate can clear the subset floor by BREAKING fewer clean days while fixing none of the
    hard ones. Noise nets are almost always negative, so "better than noise" is not "fixes
    anything". The North Pacific High did this on 2026-12-20 (4 missed goods recovered against a
    noise range of 0-5 -- i.e. no more than noise), and buoy 46092 did it on 2026-12-26: 0 of 24
    missed goods and 0 of 23 wrong greens, net -2 against a floor of -12..-3, printed OUTSIDE.
    Same family as the scoreboard's `red_miss_rose` (2026-12-25): the word stays, the misreading
    does not.
    """
    if not outside:
        return []
    if led["fixed_missed"] == 0 and led["fixed_wrong"] == 0:
        return [f"  NOTE: it fixes NOTHING -- 0 of {led['missed']} missed goods and "
                f"0 of {led['wrong']} wrong greens recovered. It clears the floor only by "
                f"creating fewer new errors than a random column does, which is not a fix of "
                f"the hard days."]
    if led["net"] <= 0:
        return [f"  NOTE: net is {led['net']:+d} -- the candidate leaves the hard days no better "
                f"than it found them. It beats the floor because the floor is negative, which "
                f"is a claim about damage avoided, not about days recovered."]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--candidate", required=True, help="comma-separated candidate columns")
    ap.add_argument("--months", default="4-9")
    ap.add_argument("--miss", type=float, default=0.06)
    ap.add_argument("--green", type=float, default=0.94)
    ap.add_argument("--live-features", action="store_true")
    ap.add_argument("--seeds", type=int, default=12, help="noise seeds for the subset floor")
    a = ap.parse_args()

    cand = [c for c in a.candidate.split(",") if c]
    df = pd.read_pickle(a.table)
    lo, hi = map(int, a.months.split("-"))
    df = df[pd.to_datetime(df.date).dt.month.between(lo, hi)].reset_index(drop=True)
    missing = [c for c in cand if c not in df.columns]
    if missing:
        raise SystemExit("table lacks candidate column(s): " + ",".join(missing))
    excl = (NOT_LIVE + BAND) if a.live_features else []

    base_cols = base_features(df, exclude=excl + cand)
    good = df.good.values.astype(int)
    print(f"{len(df)} days, {good.sum()} good, baseline {len(base_cols)} features, "
          f"candidate +{len(cand)} ({', '.join(cand)})")

    b_pr, b_red, b_grn = calls(df, base_cols, a.miss, a.green)
    print(f"baseline: {int((b_red & (good==1)).sum())} missed good, "
          f"{int((b_grn & (good==0)).sum())} wrong green\n")

    c_pr, c_red, c_grn = calls(df, base_cols + cand, a.miss, a.green)
    led = hard_day_ledger(good, b_red, b_grn, c_red, c_grn)
    print("candidate, on the baseline's hard days:")
    print(f"  missed goods recovered   {led['fixed_missed']:>3d} of {led['missed']}"
          f"   (new ones created: {led['new_missed']})  net {led['net_missed']:+d}")
    print(f"  wrong greens withdrawn   {led['fixed_wrong']:>3d} of {led['wrong']}"
          f"   (new ones created: {led['new_wrong']})  net {led['net_wrong']:+d}")
    print(f"  NET hard days improved   {led['net']:+d}\n")

    # ---- the subset floor: the same question asked of pure noise, same column count ----
    rows = []
    for seed in range(1, a.seeds + 1):
        d2 = df.copy()
        rng = np.random.default_rng(seed)
        noise = [f"_noise{i}" for i in range(len(cand))]
        for n in noise:
            d2[n] = rng.standard_normal(len(d2))
        n_pr, n_red, n_grn = calls(d2, base_cols + noise, a.miss, a.green)
        rows.append(hard_day_ledger(good, b_red, b_grn, n_red, n_grn))
        print(f"  noise seed {seed:>2d}: net {rows[-1]['net']:+3d} "
              f"(missed {rows[-1]['net_missed']:+d}, wrong green {rows[-1]['net_wrong']:+d})")

    nd = pd.DataFrame(rows)
    print(f"\n{a.seeds} noise runs of {len(cand)} column(s) -- the subset floor:")
    for k in ("fixed_missed", "net_missed", "fixed_wrong", "net_wrong", "net"):
        v = nd[k].values
        print(f"  {k:14s} mean {v.mean():+6.2f}  sd {v.std(ddof=1):5.2f}  "
              f"range {v.min():+d}..{v.max():+d}   candidate {led[k]:+d}")

    v = nd["net"].values
    z = (led["net"] - v.mean()) / v.std(ddof=1) if v.std(ddof=1) else float("nan")
    print(f"\nVERDICT on the hard days: candidate net {led['net']:+d}, "
          f"noise net {v.min():+d}..{v.max():+d} (mean {v.mean():+.2f}), z = {z:+.2f}")
    outside = led["net"] > v.max()
    print("OUTSIDE the subset floor -- worth pursuing" if outside else
          "INSIDE the subset floor -- the hard days are not being recovered either")
    for note in verdict_notes(led, outside):
        print(note)


if __name__ == "__main__":
    main()
