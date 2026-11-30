import numpy as np, pandas as pd
F=pd.read_pickle("/tmp/nc/oof2.pkl"); B=F[F.year.isin([2021,2022,2023,2026])].copy()
ride=B.truth>=16.7
print("RIDEABLE STATUS (years with buoys)")
for lo in [0.03,0.05,0.08,0.1,0.15]:
    print(f"  red if p<{lo}: misses {100*(B[ride].p_ride<lo).mean():.1f}% of rideable times · red {100*(B.p_ride<lo).mean():.0f}% of times · red right {100*(B[B.p_ride<lo].truth<16.7).mean():.0f}%")
for hi in [0.7,0.8,0.85,0.9]:
    g=B[B.p_ride>=hi]; print(f"  green if p≥{hi}: right {100*(g.truth>=16.7).mean():.0f}% · share {100*len(g)/len(B):.0f}%")
print("\nZONE ON GREEN TIMES (p_ride ≥ 0.8)")
g=B[B.p_ride>=0.8].copy(); Pz=g[["p_light","p_normal","p_nuking"]].values; Pz=Pz/Pz.sum(1,keepdims=True)
zi=g.zi.values  # 0..3
for conf in [0.5,0.6,0.7,0.8]:
    single=Pz.max(1)>=conf; top=Pz.argmax(1)+1
    # pair: top + its more likely neighbour
    nb=np.where(top==1,2,np.where(top==3,2,np.where(Pz[:,0]>Pz[:,2],1,3)))
    ok=np.where(single,zi==top,(zi==top)|(zi==nb))
    print(f"  single zone if ≥{conf:.0%}: single on {100*single.mean():.0f}% (right {100*(zi[single]==top[single]).mean():.0f}%) · pair on {100*(~single).mean():.0f}% (contains truth {100*ok[~single].mean():.0f}%) · overall right {100*ok.mean():.0f}%")
