import pandas as pd,numpy as np
R=pd.read_pickle("pred.pkl"); R=R[R.k>=1]; pv=R.pivot_table(index="D",columns="k",values="p_model").dropna()
g=pd.read_pickle("table.pkl").drop_duplicates("t").set_index("t").good
# state each evening with the last day(s) red: streak>=3
rows=[]
for D in pv.index:
    if any(g.get(D-pd.Timedelta(days=i))!=0 for i in range(3)): continue
    a=next((i for i in range(1,31) if g.get(D+pd.Timedelta(days=i))==1),None)
    gap=next((i for i in range(1,31) if D+pd.Timedelta(days=i) not in g.index),99)
    if a is None or gap<a: continue
    p=pv.loc[D].values; pred=int(np.argmax(p>=.5))+1 if (p>=.5).any() else 99; n=0
    while g.get(D-pd.Timedelta(days=n))==0:n+=1
    rows.append((D,n,a,pred,p.max(),D+pd.Timedelta(days=a)))
T=pd.DataFrame(rows,columns="D n act pred pmax ret".split())
q=T[T.pred==99]; print("no day >=50%:",len(q),"actual wait quantiles",q.act.quantile([.1,.25,.5,.75,.9]).tolist(),"back within 3 days",(q.act<=3).mean().round(2),"4-7",q.act.between(4,7).mean().round(2),">7",(q.act>7).mean().round(2))
q=q.assign(b=pd.cut(q.pmax,[0,.3,.4,.5])); print(q.groupby("b").act.agg(["size","median",lambda s:(s<=7).mean()]).round(2))
T["guess"]=T.D+pd.to_timedelta(T.pred.clip(upper=60),unit="D"); ch=[]
for r,x in T.groupby("ret"):
    x=x.sort_values("D")
    for i in range(1,len(x)):
        a,b=x.iloc[i-1],x.iloc[i]
        if a.pred<99 and b.pred<99 and (b.D-a.D).days==1: ch.append((b.guess-a.guess).days)
ch=np.array(ch); print("night to night guess: same",(ch==0).mean().round(2),"moved 1",(abs(ch)==1).mean().round(2),"more",(abs(ch)>1).mean().round(2),len(ch))
for r,x in sorted(T.groupby("ret"),key=lambda z:-len(z[1]))[:9]:
    print("returned",r.date(),"|"," ".join(f"{D:%m/%d}:{'none' if p==99 else f'{G:%m/%d}'}" for D,p,G in zip(x.D,x.pred,x.guess)))
