import sys,json; sys.path.insert(0,'/tmp/ik')
import read_ik2; read_ik2.COLMIN=180
from read_auto import read
from datetime import date
F={"184c33b3":"2023-11-26","c499909e":"2023-10-29","578bded4":"2023-10-01","5e5fc43b":"2023-08-27","d1d42806":"2023-01-29","0f0b2720":"2023-01-01","4946f1c3":"2022-11-27","7cdc0f5f":"2022-10-30","24b72cd9":"2022-09-25","e8f00681":"2022-08-28","063cf1da":"2022-01-30","e82b0d88":"2021-12-26","ed535d81":"2021-11-28","8e6414ba":"2021-10-31","69315196":"2021-09-26","494d97c2":"2021-08-29",
"38b35fba":"2026-11-01","1bb40e22":"2026-09-27","5b1f6799":"2026-08-30","da3aa9fa":"2026-02-01","1b820e43":"2025-12-28","59047e77":"2025-11-30","dd868689":"2025-10-26","0ac34c81":"2025-09-28","f3c326d1":"2025-08-31","c8c8d385":"2025-01-26","4cd16d51":"2024-12-29","1da0e013":"2024-12-01","cbfe32d4":"2024-10-27","fd639df4":"2024-09-29","87fdf9ae":"2024-09-01","ec8530d0":"2024-01-28","ae14afaf":"2023-12-31"}
out={};bad=[]
for fid,f in F.items():
    try:
        o,b,nr,nc,st=read(fid,date.fromisoformat(f))
        for k,v in o.items():
            if v and v.get("mph") and k not in out: out[k]=v
    except Exception as e: bad.append((fid,str(e)[:80]))
today="2026-11-29"
out={k:v for k,v in out.items() if k<today}
json.dump(out,open("ik_winter.json","w"))
print(len(out),"days",min(out),max(out),"bad",bad)
