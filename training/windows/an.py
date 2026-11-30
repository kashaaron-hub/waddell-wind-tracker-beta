import json, numpy as np, pandas as pd
from collections import Counter
A=json.load(open("/tmp/truthbr/ikitesurf_bluff_2021_2025.json")); A.update(json.load(open("/tmp/truthbr/ikitesurf_bluff_2026.json")))
B=[(0,"none"),(16.7,"light"),(19,"normal"),(25,"nuking")]
def cat(v):
    if v is None or np.isnan(v): return None
    c="none"
    for t,n in B:
        if v>=t: c=n
    return c
rows=[]; curves={}
for k,v in A.items():
    if not v or not v.get("mph"): continue
    mo=int(k[5:7])
    if mo<4 or mo>9: continue
    m=np.array([np.nan if x is None else x for x in v["mph"]],float); n=len(m); sp=v.get("span_h",24.0)
    hr=np.arange(n)/n*sp
    grid=np.arange(9,21,0.25)                       # 15-min grid 9:00–20:45
    g=np.interp(grid,hr,m,left=np.nan,right=np.nan)
    # 30-min rolling median to remove pixel noise
    s=pd.Series(g).rolling(3,center=True,min_periods=2).median().values
    if np.isnan(s[(grid>=10)&(grid<19)]).mean()>0.3: continue
    curves[k]=s
    def first(th):
        ok=s>=th; 
        for i in range(len(s)-1):
            if grid[i]>=9.5 and ok[i] and ok[i+1]: return grid[i]
        return None
    good=np.nansum((s>=16.7)&(grid>=10)&(grid<19))*0.25>=2
    r={"date":k,"year":int(k[:4]),"month":mo,"good":good,"on_light":first(16.7),"on_normal":first(19),"on_nuke":first(25)}
    dd=(grid>=10)&(grid<=20.5)
    if np.isfinite(s[dd]).any():
        i=np.nanargmax(np.where(dd,s,-1)); r["peak_t"]=grid[i]; r["peak"]=s[i]
    # last time ≥16.7 before 20:45
    ok=np.where(s>=16.7)[0]; r["end"]=grid[ok[-1]] if len(ok) else None
    for h in [11,12,13,14,15,16,17,18,19,20]:
        j=np.argmin(abs(grid-h)); r[f"c{h}"]=cat(s[j]); r[f"v{h}"]=s[j]
    rows.append(r)
df=pd.DataFrame(rows); df.to_pickle("/tmp/bands/days.pkl")
G=df[df.good]
print(f"days {len(df)}, good {len(G)} ({len(G)/len(df):.0%})")
def t(x): 
    return f"{int(x)}:{int(round((x-int(x))*60)):02d}"
for c,name in [("on_light","rideable (≥16.7) starts"),("on_normal","normal (≥19) starts"),("on_nuke","nuking (≥25) starts"),("peak_t","peak"),("end","last rideable")]:
    x=G[c].dropna()
    print(f"{name:26} on {len(x)/len(G):4.0%} of good days · median {t(x.median())} · middle half {t(x.quantile(.25))}–{t(x.quantile(.75))}")
print("peak speed on good days: median %.0f mph, middle half %.0f–%.0f"%tuple(G.peak.quantile([.5,.25,.75])))
print("\ncategory share on good days by hour:")
order=["none","light","normal","nuking"]
tab=pd.DataFrame({h:G[f"c{h}"].value_counts(normalize=True).reindex(order).fillna(0) for h in [11,12,13,14,15,16,17,18,19,20]})
print((tab*100).round(0).astype(int).to_string())
print("\nby month (good-day medians): start / normal / peak time / peak mph / last rideable")
for mo,g in G.groupby("month"):
    print(mo, len(g), *(t(g[c].dropna().median()) if g[c].notna().any() else "-" for c in ["on_light","on_normal","peak_t"]), f"{g.peak.median():.0f}", t(g.end.dropna().median()))
