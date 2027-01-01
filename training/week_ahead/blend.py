"""Single forecast sources against blends, same days, leave one year out."""
import numpy as np,pandas as pd,os
from joblib import Parallel,delayed
from scipy.optimize import minimize
from sklearn.metrics import log_loss
import ev
def nw(u,v): return -(v*np.cos(np.radians(315))+u*np.sin(np.radians(315)))*2.23694
c=lambda x:(x-273.15)*1.8+32
P=dict(wad=(37.05,-122.38),bod=(38.3,-123.4),sur=(36.3,-122.1),sfo=(37.62,-122.4),sac=(38.5,-121.5),acv=(41,-124.1),mry=(36.6,-121.9),ton=(38,-117.2),off=(38,-130),soc=(34,-120),rno=(39.5,-119.8))
ix=lambda p:(round((44-P[p][0])/.5),round((P[p][1]+360-224)/.5))
NP=["wad","beach","bod","sur","sfo","sac","mod","fat","rbl","sns","hmb"]
def ecf(D,k):
    f=f"out_ec/{D:%Y-%m-%d}.npy"
    if not os.path.exists(f): return {}
    a=np.load(f)[k]; g=lambda i,p:a[(i,)+ix(p)]; pr=lambda p:g(0,p)/100
    return dict(e_wad=nw(g(1,"wad"),g(2,"wad")),e_bod=nw(g(1,"bod"),g(2,"bod")),e_sur=nw(g(1,"sur"),g(2,"sur")),e_925=nw(g(7,"wad"),g(8,"wad")),e_ss=pr("sfo")-pr("sac"),e_am=pr("acv")-pr("mry"),e_os=pr("off")-pr("sac"),e_st=pr("sfo")-pr("ton"),
      e_tsac=c(g(3,"sac")),e_heat=c(g(3,"sac"))-c(g(3,"wad")),e_850=c(g(4,"wad")),e_inv=c(g(5,"wad"))-c(g(3,"wad")),e_z=g(6,"wad")/10,e_zns=(g(6,"acv")-g(6,"soc"))/10,e_zg=(g(6,"off")-g(6,"rno"))/10)
def nbf(D,k):
    f=f"out_nbm/{D:%Y-%m-%d}.npy"
    if not os.path.exists(f) or k<1: return {}
    a=np.load(f)[k-1]; i={p:n for n,p in enumerate(NP)}; w=lambda p:a[0,i[p]]*np.cos(np.radians(a[1,i[p]]-315))*2.23694
    return {**{"n_"+p:w(p) for p in("wad","beach","bod","sur","sfo","sns","hmb")},"n_spd":a[0,i["beach"]]*2.23694,"n_tsac":c(a[2,i["sac"]]),"n_fat":c(a[2,i["fat"]]),"n_heat":c(a[2,i["sac"]])-c(a[2,i["wad"]])}
df=ev.df; df=df[df.k>=1].reset_index(drop=True)
X=pd.DataFrame([{**ecf(D,k),**nbf(D,k)} for D,k in zip(df.D,df.k)]); df=pd.concat([df,X],axis=1)
SRC={"GEFS":[x for x in ev.W if not x.startswith("f_g")],"GFS":[x for x in ev.W if x.startswith("f_g")],"ECMWF":[x for x in X if x[0]=="e"],"NBM":[x for x in X if x[0]=="n"]}
def run(names,label):
    d=df.dropna(subset=[{"GEFS":"f_nw_wad","GFS":"f_gnw_wad","ECMWF":"e_wad","NBM":"n_wad"}[n] for n in names]); yrs=sorted(d.year.unique())
    def job(k,y):
        q=d[d.k==k]; tr,te=q[q.year!=y],q[q.year==y].copy(); iy=[z for z in yrs if z!=y]; inner=np.zeros((len(tr),len(names)))
        for j,n in enumerate(names):
            te["p_"+n]=ev.fitp(tr,te,SRC[n]+["s1","c1"])
            for z in iy: m=(tr.year==z).values; inner[m,j]=ev.fitp(tr[~m],tr[m],SRC[n]+["s1","c1"])
        te["p_pooled"]=ev.fitp(tr,te,sum((SRC[n] for n in names),[])+["s1","c1"])
        P_=te[["p_"+n for n in names]].values; te["p_equal"]=P_.mean(1); te["sd"]=P_.std(1)
        sm=lambda w:np.exp(w)/np.exp(w).sum(); L=lambda w:log_loss(tr.good,(inner@sm(w)).clip(.01,.99))+.01*(w**2).sum()
        w=sm(minimize(L,np.zeros(len(names)),method="Nelder-Mead").x); te["p_weighted"]=P_@w
        for n,a in zip(names,w): te["w_"+n]=a
        return te
    R=pd.concat(Parallel(4)(delayed(job)(k,y) for k in range(1,8) for y in yrs)).sort_values("D").reset_index(drop=True)
    # recent-error weights: each source scored on the calls verified in the last 30 days, same day out
    pr=np.zeros(len(R))
    for (k,y),q in R.groupby(["k","year"]):
        l=np.stack([-(q.good*np.log(q["p_"+n].clip(.02,.98))+(1-q.good)*np.log(1-q["p_"+n].clip(.02,.98))) for n in names],1); 
        for a,(i,r) in enumerate(q.iterrows()):
            m=((q.t<=r.D)&(q.t>r.D-pd.Timedelta(days=30))).values; w=np.exp(-4*l[m].mean(0)) if m.sum()>=7 else np.ones(len(names)); pr[i]=(q[["p_"+n for n in names]].values[a]*w).sum()/w.sum()
    R["p_recent"]=pr; R.to_pickle(f"blend_{label}.pkl"); C=["p_"+n for n in names]+["p_equal","p_weighted","p_recent","p_pooled","p_month" if 0 else "p_equal"][:4]
    print("\n##",label,"years",yrs,"days per lead",R.groupby("k").size().min()); g=R.groupby("k")
    print("log loss"); print(pd.DataFrame({k:{x:log_loss(q.good,q[x].clip(.01,.99)) for x in C} for k,q in g}).assign(avg3_7=lambda t:t[[3,4,5,6,7]].mean(1)).round(3).to_string())
    print("right"); print(pd.DataFrame({k:{x:((q[x]>.5)==q.good).mean() for x in C} for k,q in g}).assign(avg3_7=lambda t:t[[3,4,5,6,7]].mean(1)).round(3).to_string())
    print("weights"); print(g[["w_"+n for n in names]].mean().round(2).T.to_string())
    q=R[R.k>=3].copy(); q["agree"]=q.groupby("k").sd.transform(lambda s:pd.qcut(s,3,labels=["agree","mid","disagree"]).astype(str)); q["ok"]=(q.p_equal>.5)==q.good; q["conf"]=(q.p_equal-.5).abs()+.5
    print("agreement, days 3-7"); print(q.groupby("agree").agg(right=("ok","mean"),said=("conf","mean"),n=("ok","size")).round(3).to_string())
if __name__=="__main__":
    import sys
    if sys.argv[1]=="six": run(["GEFS","GFS","NBM"],"six")
    elif sys.argv[1]=="ec": run(["GEFS","GFS","ECMWF"],"ec")
    else: run(["GEFS","GFS","ECMWF","NBM"],"four")
