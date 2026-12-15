import json,numpy as np,pandas as pd,sys,re,glob
TB='/home/claude/truthbr/'; NEW=json.load(open('/mnt/user-data/uploads/Desktop/_waddell_reread_work/reread_all.json'))
SRC='week-strip re-read 2026-12-15 (read_week.py; station gate passed)'
stats={}
for fn,yrs in [('ikitesurf_bluff_2021_2025.json',range(2021,2026)),('ikitesurf_bluff_2026.json',[2026])]:
    A=json.load(open(TB+fn)); n_rep=n_add=n_gl_before=0
    n_gl_before=sum(1 for k,v in A.items() if v and v.get('gust') and '04'<=k[5:7]<='09')
    for d,v in NEW.items():
        if int(d[:4]) not in yrs or not ('04'<=d[5:7]<='09'): continue
        e={'mph':v['mph'],'gust':v['gust'],'lull':v['lull'],'span_h':24.0,'w':288,'src':SRC,'n_reads':v['n_reads'],'step_mph':v['step']}
        if d in A: n_rep+=1
        else: n_add+=1
        A[d]=e
    json.dump(dict(sorted(A.items())),open(TB+fn,'w'),separators=(',',':'))
    summer=[k for k,v in A.items() if v and v.get('mph') and '04'<=k[5:7]<='09']
    stats[fn]=dict(replaced=n_rep,added=n_add,summer_days=len(summer),with_gust_lull=sum(1 for k in summer if A[k].get('gust')),gust_lull_before=n_gl_before)
print(json.dumps(stats,indent=1))
