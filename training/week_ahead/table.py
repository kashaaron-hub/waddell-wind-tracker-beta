import sys,os,json,glob,numpy as np,pandas as pd
sys.path[:0]=['/home/user/b_main/training','/home/user/b_main/training/summer_model','/home/user/b_main/backend']
import shared_build as SB
T='/home/user/b_truth'
good={pd.Timestamp(k):int(v) for k,v in SB.labels_from_truth(T).items()}
spd={}   # mph held for a total of 2 hours, 10:00-19:00 (good <=> >= 16.7)
for f in ("ikitesurf_bluff_2021_2025.json","ikitesurf_bluff_2026.json"):
    for d,v in json.load(open(f"{T}/{f}")).items():
        m=v.get("mph")
        if not m: continue
        w,sp=len(m),v.get("span_h",24.); x=sorted([m[i] or 0 for i in range(w) if 10<=i/w*sp<19],reverse=True)
        n=int(np.ceil(120/(sp*60/w))); spd[pd.Timestamp(d)]=x[n-1]
P=dict(wad=(37.05,-122.38),bod=(38.3,-123.4),sur=(36.3,-122.1),sfo=(37.62,-122.4),sac=(38.5,-121.5),mod=(37.62,-120.95),fat=(36.8,-119.7),
       rbl=(40.2,-122.2),acv=(41,-124.1),mry=(36.6,-121.9),rno=(39.5,-119.8),ton=(38,-117.2),off=(38,-130),far=(40,-135),soc=(34,-120))
def ix(src,p):
    la,lo=P[p]; lo+=360
    return (round((44-la)/.5),round((lo-224)/.5)) if src=="ge" else (round((42-la)/.25),round((lo-232)/.25))
def nw(u,v): return -(v*np.cos(np.radians(315))+u*np.sin(np.radians(315)))*2.23694
def feats(a,g):
    G=lambda i,p:a[(slice(None),i)+ix("ge",p)]; F=lambda i,p:g[(slice(None),i)+ix("gf",p)]
    f={}
    for p in("wad","bod","sur"):
        f["nw_"+p]=nw(G(4,p),G(5,p)); f["gnw_"+p]=nw(F(2,p),F(3,p))
    f["nw925"]=nw(G(9,"wad"),G(10,"wad"))
    pr=lambda p:G(0,p)/100
    f["p_sfo_sac"]=pr("sfo")-pr("sac"); f["p_acv_mry"]=pr("acv")-pr("mry"); f["p_sfo_rno"]=pr("sfo")-pr("rno"); f["p_off_sac"]=pr("off")-pr("sac"); f["p_sfo_ton"]=pr("sfo")-pr("ton"); f["p_off"]=pr("off"); f["p_sfo_soc"]=pr("sfo")-pr("soc")
    f["gp_sfo_sac"]=(F(0,"sfo")-F(0,"sac"))/100; f["gp_sfo_mod"]=(F(0,"sfo")-F(0,"mod"))/100
    c=lambda x:(x-273.15)*1.8+32
    for p in("sac","fat","rbl"): f["tx_"+p]=c(G(3,p))
    f["heat"]=c(G(1,"sac"))-c(G(1,"wad")); f["t925_sac"]=c(G(8,"sac")); f["t850_wad"]=c(G(7,"wad")); f["inv"]=c(G(8,"wad"))-c(G(1,"wad")); f["ginv"]=c(F(5,"wad"))-c(F(1,"wad")); f["hpbl"]=F(4,"wad")
    f["z_wad"]=G(6,"wad")/10; f["z_grad"]=(G(6,"off")-G(6,"rno"))/10; f["z_ns"]=(G(6,"acv")-G(6,"soc"))/10; f["rh"]=G(2,"sac"); f["cloud"]=G(11,"wad")
    f["nw_slope"]=f["nw_bod"]-f["nw_sur"]
    return f
rows=[]
for p in sorted(glob.glob("out/ge_*.npy")):
    d=p[7:-4]
    if "tmp" in d or not os.path.exists(f"out/gf_{d}.npy"): continue
    f=feats(np.load(p),np.load(f"out/gf_{d}.npy")); D=pd.Timestamp(d)
    st=0; x=D
    while x in good and good[x]==good.get(D): st+=1; x-=pd.Timedelta(days=1)
    l5=[good[D-pd.Timedelta(days=i)] for i in range(5) if D-pd.Timedelta(days=i) in good]
    for k in range(8):
        t=D+pd.Timedelta(days=k)
        if t not in good or not(4<=t.month<=9): continue
        r=dict(D=D,t=t,k=k,year=t.year,good=good[t],spd=spd[t],doy=t.dayofyear,today=good.get(D,np.nan),streak=(st if good.get(D) else -st) if D in good else np.nan,last5=np.mean(l5) if l5 else np.nan)
        for n,v in f.items():
            r["f_"+n]=v[k]
        for n in("p_sfo_sac","p_off_sac","tx_sac","nw_bod","t850_wad","z_wad"):
            r["d_"+n]=f[n][k]-f[n][k-1] if k else np.nan
        rows.append(r)
df=pd.DataFrame(rows); df.to_pickle("table.pkl"); print(df.shape,df.groupby(["k","year"]).size().unstack().to_string()); print(df.filter(like="f_").isna().mean().max())
