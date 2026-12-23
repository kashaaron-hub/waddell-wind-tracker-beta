"""Read one full-width month view with rd2 + the strip clock, and print it against stored truth (2026-12-22 run,
kept as run). A row's step (10 or 20 mph a line) is typed from its axis labels. Trust it only if the controls match."""
import sys, json, numpy as np
from datetime import date, timedelta
sys.path[:0]=["/home/claude/wwt/training/screenshots/week_strip","/home/claude/wwt/training/screenshots"]
import types; src=open("/home/claude/wwt/training/screenshots/week_strip/rd2.py").read().replace("sys.path.insert(0,'wwt/training/screenshots')","")
m=types.ModuleType("rd2"); exec(src.split("if __name__")[0],m.__dict__); rm=m.rm
from PIL import Image
N=288; reads={}
for f in ("fe9c4479","820b40d1"):
    a=np.asarray(Image.open(f"/root/.claude/uploads/a54bb663-f940-5c06-aed6-cf16306729c2/{f}-image.png").convert("RGB")).astype(int)
    top=392 if f[0]=="f" else 356; k=3456/2383
    box=(int(top*k),int((top+330)*k),int(410*k),int(1790*k))
    g=m.geometry(a,box); cols,rows,info=g
    print(f,"cols",len(cols),[c[1]-c[0] for c in cols],"rows",len(rows),[r[1]-r[0] for r in rows],"span",cols[-1][1]-cols[0][0])
    z=(cols[-1][1]-cols[0][0])/2341 if len(sys.argv)<2 else float(sys.argv[1]); P=338.7*z; x0=cols[0][0]; print("scale",round(z,4))
    step=[1,1,1,2]
    for ri in range(4):
        ra,rb=rows[ri]; cs=[]
        for ci,(ca,cb) in enumerate(cols):
            sub=a[ra:rb,ca:cb]; fl=info["fill"][ra:rb,ca:cb]
            c=dict(kind="hl") if info["yel"][ra:rb,ca:cb].mean()>.3 else m.cell_read(sub,fl); c["x"]=ca-x0; cs.append(c)
        ok=[c for c in cs if c["kind"]=="ok" and c["sp"]]; sp=np.median([c["sp"] for c in ok]); zero=np.median([c["zero"] for c in ok])
        print(" row",ri,"spacing",sp,"lines",[c.get("nl") for c in cs])
        for fld,y in (("mph","ya"),("gust","yg"),("lull","yl")):
            L=int(7*P)+10; s=np.full(L,np.nan)
            for c in cs:
                if c["kind"]!="ok": continue
                v=(zero-c[y])/sp*10*step[ri]; e=min(L,c["x"]+len(v)); s[c["x"]:e]=v[:e-c["x"]]
            for d in range(7):
                xi=np.round(1.5*z+(d+(np.arange(N)+.5)/N)*P).astype(int); q=np.full(N,np.nan); o=xi<L; q[o]=s[xi[o]]
                reads.setdefault(str(date(2026,11,29)+timedelta(ri*7+d)),{}).setdefault(fld,[]).append(q)
R={d:{k:np.nanmean(np.array(v),0) for k,v in x.items()} for d,x in reads.items()}
A,B=[{d:x["mph"][i] for d,x in reads.items()} for i in (0,1)]
print("two captures differ (median mph)",round(float(np.nanmedian(np.concatenate([np.abs(A[d]-B[d]) for d in A]))),2))
T=json.load(open("/tmp/tr2/ikitesurf_bluff_winter_2021_2026.json"))
def mins(v): 
    h=(np.arange(len(v))+.5)/len(v)*24; w=(h>=10)&(h<19); return int(np.nansum(w&(v>=16.7))*1440/len(v))
print("CONTROL vs stored");
for d in sorted(R):
    n=R[d]["mph"]; s=T.get(d); line=f"{d} read max {np.nanmax(n) if np.isfinite(n).any() else float('nan'):5.1f} rideable {mins(n):4d}m cover {np.isfinite(n).mean():.2f}"
    if s and s.get("mph"):
        o=np.array([np.nan if x is None else x for x in s["mph"]],float); o=np.interp((np.arange(N)+.5)/N,(np.arange(len(o))+.5)/len(o),o)
        ok=np.isfinite(o)&np.isfinite(n); best=min(range(-24,25),key=lambda k:np.nanmean(np.abs(np.roll(n,k)-o)))
        line+=f" | stored max {np.nanmax(o):5.1f} rideable {mins(o):4d}m  med diff {np.median(np.abs(o-n)[ok]):.2f} r {np.corrcoef(o[ok],n[ok])[0,1]:.3f} best shift {best*5}min"
    print(line)
import pickle; pickle.dump(R,open("/tmp/rd/R.pkl","wb"))
