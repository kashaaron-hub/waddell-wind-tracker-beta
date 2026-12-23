"""Winter model against the live station rules, and how much the cutoff choice and luck matter.
    python training/winter_check.py      (needs winter_members.py run first)"""
import pickle
from winter import *  # noqa: F401,F403
from hybrid import avg

O = pickle.load(open("/tmp/ml/winter_members.pkl", "rb")); a, b = O["eve"], O["run9"]; t = a[0]
y, c, W = t.good.values.astype(int), t.core.values, t.winter.values


def status(m, miss, green):
    s = np.empty(len(y), object)
    for z in np.unique(W):
        q = (W != z) & c; r, k = lead(m[1][z][q], y[q], miss, green); p = m[0][W == z]; s[W == z] = np.where(p < r, "red", np.where(p >= k, "green", "orange"))
    return s


M = {"evening run": avg(list(a[1].values()))}; M["both runs"] = avg([M["evening run"], avg(list(b[1].values()))])
for n, m in M.items():
    print("\n" + n)
    for miss in (.03, .06, .1, .15):
        for gr in (.7, .75, .8, .85, .9): show(f"  miss {miss} green {gr}", status(m, miss, gr), y, m[0], c)
s = status(M["both runs"], .06, .8); rb = b[0]
for r in ("wfm2_9", "wfm2_11"):
    x = pd.DataFrame({"model": s[c], "rules": rb[r].values[c], "g": y[c]}); print("\n", r); print(x.groupby(["model", "rules"]).g.agg(["size", "sum"]))
n = t.ndf.values; miss_n, miss_m = c & (y == 1) & (n == "red"), c & (y == 1) & (status(M["evening run"], .06, .8) == "red")
print("\nNDF-1 missed only by it", (miss_n & ~miss_m).sum(), "| only by the model", (miss_m & ~miss_n).sum(), "| both", (miss_n & miss_m).sum())
for z in np.unique(W): q = c & (W == z); print(z, "good", y[q].sum(), "missed", (q & (y == 1) & (s == "red")).sum(), "greens", (q & (s == "green")).sum(), "right", (q & (s == "green") & (y == 1)).sum())
