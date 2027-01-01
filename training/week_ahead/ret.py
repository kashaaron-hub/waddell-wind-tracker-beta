import numpy as np,pandas as pd
R=pd.read_pickle("pred.pkl"); R=R[R.k>=1]
G=pd.read_pickle("table.pkl"); good=G.drop_duplicates("t").set_index("t").good
def table(kind):
    rows=[]
    for D,d in R.groupby("D"):
        d=d.sort_values("k"); t=d.today.iloc[0]; st=abs(d.streak.iloc[0])
        want=0 if kind=="return" else 1
        if t!=want or st<3 or list(d.k)!=list(range(1,8)): continue
        flip=(d.good.values!=want); act=int(np.argmax(flip))+1 if flip.any() else 8
        r=dict(D=D,act=act)
        for m in("model","streak"):
            p=d["p_"+m].values if want==0 else 1-d["p_"+m].values
            for th in(.4,.5,.6): r[f"{m}{th}"]=int(np.argmax(p>=th))+1 if (p>=th).any() else 8
        rows.append(r)
    return pd.DataFrame(rows)
for kind in("return","break"):
    T=table(kind); T.to_pickle(kind+".pkl"); base=int(T.act.median()); T["const"]=base
    print("\n==",kind,len(T),"days in a 3+ day spell; actual days until it flips:",T.act.value_counts().sort_index().to_dict())
    for c in [c for c in T if c not in("D","act")]:
        e=(T[c]-T.act).abs(); print(c,"exact",round((e==0).mean(),2),"within1",round((e<=1).mean(),2),"within2",round((e<=2).mean(),2),"bias",round((T[c]-T.act).mean(),2))
    print("model0.5 by actual days to go (share exact / within 1 / said later / said sooner)")
    print(T.assign(ex=T["model0.5"]==T.act,w1=(T["model0.5"]-T.act).abs()<=1,late=T["model0.5"]>T.act+1,soon=T["model0.5"]<T.act-1).groupby("act")[["ex","w1","late","soon"]].mean().join(T.act.value_counts().rename("n")).round(2).to_string())
