"""Queue item 32: does Half Moon Bay pick up before the Bluff, by how long, and is it worth a line on the page?

April to September, 2021-26. Bluff start = first half-hour from 9 AM averaging 16.7 mph that holds for the next one.
Half Moon Bay start = first report from 7 AM with a northwest component of THR knots, and the next report agrees.
The control matters: a wind that usually starts at 1 PM "leads" anything that starts earlier. So each HMB start is
compared with days at the SAME clock hour, still quiet at the Bluff, on which HMB had not yet picked up.
    python training/hmb_lead.py
"""
import json
import numpy as np, pandas as pd
A = {}
for f in ("2021_2025", "2026"): A.update(json.load(open(f"/tmp/truthbr/ikitesurf_bluff_{f}.json")))
B = {}
for d, v in A.items():
    if not v or not v.get("mph") or not 4 <= int(d[5:7]) <= 9: continue
    m = np.array([np.nan if x is None else x for x in v["mph"]], float); h = np.arange(len(m)) / len(m) * v.get("span_h", 24.)
    q = np.array([np.nanmean(m[(h >= a) & (h < a + .5)]) if np.isfinite(m[(h >= a) & (h < a + .5)]).any() else np.nan for a in np.arange(9, 20, .5)])
    on = [i for i in range(len(q) - 1) if q[i] >= 16.7 and q[i + 1] >= 16.7]
    if np.isfinite(q).sum() >= 16: B[d] = 9 + on[0] / 2 if on else np.nan
x = pd.concat([pd.read_csv(f"/tmp/dat/{y}_KHAF.csv") for y in range(2021, 2027)]); t = pd.to_datetime(x.valid).dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles")
x["d"], x["h"] = t.dt.strftime("%Y-%m-%d"), t.dt.hour + t.dt.minute / 60; s, k = pd.to_numeric(x.sknt, errors="coerce"), pd.to_numeric(x.drct, errors="coerce")
x["nw"] = np.where(s == 0, 0, s * np.cos(np.radians(k - 315))); x = x.dropna(subset=["nw"]).sort_values(["d", "h"])
days = {d: g[(g.h >= 7) & (g.h < 19)][["h", "nw"]].values for d, g in x.groupby("d")}; days = {d: v for d, v in days.items() if d in B and len(v) >= 8}
print(len(days), "days, Bluff turned on:", sum(np.isfinite(B[d]) for d in days))
for thr in (6, 8, 10):
    H = {d: next((v[i, 0] for i in range(len(v) - 1) if v[i, 1] >= thr and v[i + 1, 1] >= thr), np.nan) for d, v in days.items()}
    both = [d for d in days if np.isfinite(H[d]) and np.isfinite(B[d])]; L = np.array([B[d] - H[d] for d in both]); late = [d for d in both if H[d] >= 9]
    LL = np.array([B[d] - H[d] for d in late])
    print(f"\nHMB {thr} kt NW. Both turned on: {len(both)} days. HMB first on {100*(L > 0).mean():.0f}%, median lead {np.median(L):.1f} h, middle half {np.percentile(L, 25):.1f} to {np.percentile(L, 75):.1f} h; "
          f"only HMB starts after 9 AM ({len(late)} days): median {np.median(LL):.1f} h, middle half {np.percentile(LL, 25):.1f} to {np.percentile(LL, 75):.1f}; within 30 to 60 min on {100*((LL >= .5) & (LL <= 1)).mean():.0f}%")
    rows = []
    for a in range(9, 17):
        quiet = [d for d in days if not B[d] < a + 1]                      # not blowing at the Bluff before the end of this hour
        hit = [d for d in quiet if a <= H[d] < a + 1]; not_yet = [d for d in quiet if not H[d] < a + 1]
        f = lambda S, w: 100 * np.mean([B[d] < a + 1 + w for d in S]) if len(S) >= 15 else np.nan
        rows.append((f"{a}:00", len(hit), f(hit, 1), f(hit, 2), f(hit, 9), len(not_yet), f(not_yet, 1), f(not_yet, 2), f(not_yet, 9)))
    print(pd.DataFrame(rows, columns="HMB_starts_in days on_within_1h within_2h later_today | days_HMB_quiet within_1h_ within_2h_ later_today_".replace("| ", "").split()).round(0).to_string(index=False))
