import sys; sys.path.insert(0,"/tmp/ml")
from feat import *
import pandas as pd
GLAT=[round(36.80+0.1*i,2) for i in range(8)]; GLON=[round(-122.90+0.1*j,2) for j in range(10)]
def hrrr(y):
    p=f"{D}/{y}_hrrr.csv"
    if not os.path.exists(p): return {}
    out={}
    for r in csv.DictReader(open(p)):
        out[(r["date"],r["kind"],r["valid_pt"],r["point"])]={k:num(r[k]) for k in ("u_kt","v_kt","spd_kt","dir_deg","mslp_mb","t_f")}
    return out
def coops(y,st,prod):
    p=f"{D}/{y}_coops_{st}_{prod}.csv"; rows=[]
    if not os.path.exists(p): return S([])
    for line in open(p).read().splitlines()[1:]:
        t=line.split(",")
        if len(t)<2 or t[0].startswith(("Error","Date")): continue
        try: ts=datetime.strptime(t[0].strip(),"%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except: continue
        if prod=="wind": rows.append((ts,num(t[1]),num(t[2])))
        else: rows.append((ts,num(t[1])))
    return S(rows)
def gridstats(r):
    if not r or not r.get("grid"): return None
    c=[num(x) for x in r["grid"].split(";")]
    if len(c)!=80: return None
    a=np.array([np.nan if v is None else v for v in c]).reshape(8,10)
    fog=a>=0.5
    tot=np.nanmean(a)
    lons=np.array(GLON)+0.05; lats=np.array(GLAT)+0.05
    w=np.nan_to_num(a)
    ce=(w.sum(0)*lons).sum()/w.sum() if w.sum()>0 else np.nan     # fog centroid lon
    cn=(w.sum(1)*lats).sum()/w.sum() if w.sum()>0 else np.nan     # fog centroid lat
    near=np.nanmean(a[2:4,4:7])  # around Waddell 37.0-37.2,-122.5..-122.2
    far=np.nanmean(a[:, :3])     # far offshore band
    return tot,ce,cn,near,far
def build2(years,hour=9):
    base=pd.DataFrame(build(years,hour)).set_index("date")
    rows=[]
    for y in years:
        A={st:S(load_asos(y,st)) for st in ("KLVK","KSJC","KNUQ","KSNS","KMOD","KACV","KRBL","KSFO","KMRY","KHAF")}
        Hh=hrrr(y); F=load_fog(y)
        W={st:coops(y,st,"water_temperature") for st in ("9413450","9414290","9413745")}
        FP=coops(y,"9414290","wind")
        bt={}
        bp=f"/tmp/btr/{y}_days.csv" if y<2026 else "/tmp/bt2026_v2.csv"
        if os.path.exists(bp):
            for r in csv.DictReader(open(bp)): bt[r["date"]]=r
        for k in base.index[base.year==y]:
            d=date.fromisoformat(k); f={"date":k}
            t=datetime(d.year,d.month,d.day,hour,0,tzinfo=PT).astimezone(timezone.utc); t1=t-timedelta(hours=1)
            def P(st,tt=t): v,_=A[st].get(tt,3,90); return v
            def Tm(st): v,_=A[st].get(t,4,90); return v
            for a,b,nm in (("KACV","KMRY","grad_acv_mry"),("KRBL","KSFO","grad_rbl_sfo"),("KSFO","KSJC","grad_sfo_sjc"),("KSFO","KMOD","grad_sfo_mod"),("KMRY","KSNS","grad_mry_sns")):
                pa,pb=P(a),P(b); f[nm]=pa-pb if pa and pb else np.nan
            pa,pb,qa,qb=P("KSFO"),P("KMOD"),P("KSFO",t1),P("KMOD",t1)
            for st in ("KLVK","KSJC","KMOD","KSNS"):
                v=Tm(st); f[st+"_t"]=v if v else np.nan
            th=Tm("KHAF"); f["lvk_haf_dt"]=f["KLVK_t"]-th if th and not np.isnan(f["KLVK_t"]) else np.nan
            # HRRR 9am analysis
            def h(kind,vt,pt,key):
                v=Hh.get((k,kind,vt,pt),{}).get(key); return np.nan if v is None else v
            for pt in ("b46012","b46042","b46026","waddell_off","anonuevo_off","waddell","hmb"):
                s,dd=h("anl9","09:00",pt,"spd_kt"),h("anl9","09:00",pt,"dir_deg")
                f["h_"+pt+"_nw"]=s*math.cos(math.radians(dd-315)) if not np.isnan(s) and not np.isnan(dd) else np.nan
                f["h_"+pt+"_spd"]=s
            m=lambda pt:h("anl9","09:00",pt,"mslp_mb")
            f["h_grad_off_sjc"]=m("waddell_off")-m("sjc"); f["h_grad_off_sal"]=m("waddell_off")-m("salinas")
            f["h_grad_46012_mod"]=m("b46012")-m("modesto"); f["h_grad_sfo_sac"]=m("sfo")-m("sac")
            f["h_ridge_minus_beach"]=h("anl9","09:00","ridge","t_f")-h("anl9","09:00","waddell","t_f")
            # HRRR 9am-run forecast for 1-4pm at Waddell offshore
            fc=[h("run9",vt,"waddell_off","spd_kt")*math.cos(math.radians(h("run9",vt,"waddell_off","dir_deg")-315)) for vt in ("13:00","14:00","15:00","16:00")]
            f["h_fc_nw_mean"]=np.nanmean(fc) if not all(np.isnan(fc)) else np.nan
            f["h_fc_nw_max"]=np.nanmax(fc) if not all(np.isnan(fc)) else np.nan
            fe=[h("eve",vt,"waddell_off","spd_kt")*math.cos(math.radians(h("eve",vt,"waddell_off","dir_deg")-315)) for vt in ("13:00","14:00","15:00","16:00")]
            f["h_eve_nw_mean"]=np.nanmean(fe) if not all(np.isnan(fe)) else np.nan
            # fog grid movement
            H0=f"{hour:02d}:00"; H2=f"{max(hour-2,6):02d}:00"
            g7=gridstats(F.get((k,H2))); g9=gridstats(F.get((k,H0)) or F.get((k,f"{min(hour,13):02d}:30")))
            for nm,g in (("g9",g9),("g7",g7)):
                for i,lab in enumerate(("tot","lon","lat","near","far")): f[f"{nm}_{lab}"]=g[i] if g else np.nan
            if g7 and g9:
                f["fog_move_east"]=g9[1]-g7[1]; f["fog_move_north"]=g9[2]-g7[2]; f["fog_tot_change"]=g9[0]-g7[0]; f["fog_near_change"]=g9[3]-g7[3]
            else: f["fog_move_east"]=f["fog_move_north"]=f["fog_tot_change"]=f["fog_near_change"]=np.nan
            r9=F.get((k,H0)) or F.get((k,f"{hour-1:02d}:30")); r7=F.get((k,H2))
            for reg in ("coast","offshore","mbay","hills"):
                f[f"fog_{reg}_09"]=num(r9[reg]) if r9 and num(r9[reg]) is not None else np.nan
                f[f"fog_{reg}_07"]=num(r7[reg]) if r7 and num(r7[reg]) is not None else np.nan
            f["fog_clearing"]=f["fog_coast_07"]-f["fog_coast_09"]
            # water temps (upwelling)
            for st,nm in (("9413450","wt_mry"),("9414290","wt_sf"),("9413745","wt_sc")):
                v,_=W[st].get(t,1,180); f[nm]=v if v else np.nan
            v,row=FP.get(t,1,60); f["fp_nw"]=v*math.cos(math.radians(row[2]-315)) if v is not None and row and row[2] is not None else np.nan
            # balloon / original rules
            b=bt.get(k,{})
            f["marine_layer_ft"]=num(b.get("marine_layer_ft")) or np.nan
            f["inv_9am"]=num(b.get("inversion_9am_f")); f["inv_9am"]=np.nan if f["inv_9am"] is None else f["inv_9am"]
            rows.append(f)
    ext=pd.DataFrame(rows).set_index("date")
    base=base.drop(columns=[c for c in ext.columns if c in base.columns])
    return base.join(ext).reset_index()
