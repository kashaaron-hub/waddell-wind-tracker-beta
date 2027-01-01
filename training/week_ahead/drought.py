import pandas as pd,numpy as np,sys
R=pd.read_pickle(sys.argv[1]); col=sys.argv[2]; R=R[R.k>=1]; Lmin=int(sys.argv[3])
g=pd.read_pickle("table.pkl").drop_duplicates("t").set_index("t").good
pv=R.pivot_table(index="D",columns="k",values=col)
rets=[]
for t in g.index:
    if g[t]!=1: continue
    n=0
    while g.get(t-pd.Timedelta(days=n+1))==0: n+=1
    if n>=Lmin: rets.append((t,n))
rows=[]
for t,n in rets:
    for a in range(1,min(n,7)+1):
        D=t-pd.Timedelta(days=a)
        if D not in pv.index or pv.loc[D].isna().any(): continue
        p=pv.loc[D].values; pred=int(np.argmax(p>=.5))+1 if (p>=.5).any() else 8
        rows.append(dict(t=t,a=a,pred=pred,e=pred-a,shown=p[a-1]))
T=pd.DataFrame(rows); print(f"droughts of {Lmin}+ bad days that ended: {len(rets)}")
print(T.groupby("a").agg(n=("e","size"),exact=("e",lambda s:(s==0).mean()),w1=("e",lambda s:(s.abs()<=1).mean()),w2=("e",lambda s:(s.abs()<=2).mean()),chance_shown_for_real_day=("shown","median")).round(2).T.to_string())
