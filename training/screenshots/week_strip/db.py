import json,pickle,calendar,numpy as np,sys
from datetime import date,timedelta
sys.path.insert(0,'.'); import readall
N=288
o={x[0]:x for x in json.load(open('ocr2.json'))}
R=pickle.load(open('rd2.pkl','rb'))
AX=dict(json.load(open('axis.json')))
from collections import Counter
def row_step(n,i,cells):
    L=[{490:40,49:40,300:30}.get(x,x) for x in AX[n][i]]; L=[x for x in L if x in (10,20,30,40,50,60,70,80)]
    ok=[c for c in cells if c['r']==i and c['kind']=='ok']
    if not ok: return None,L
    nl=Counter(c['nl'] for c in ok).most_common(1)[0][0]
    spH=float(np.median([c['sp']/c['H'] for c in ok]))
    if any(x in (10,30,50,70) for x in L): return 10,L
    if L and max(L)/nl in (20,): return 20,L
    if L and max(L)/nl==10: return 10,L
    if L and set(L)<={20,40,60,80} and len(L)>=2: return 20,L
    return None,L
def weeks(month):
    y,m=map(int,month.split('-')); d=date(y,m,1); off=(d.weekday()+1)%7
    return 5 if off<=3 else 6
def first_sunday(month):
    y,m=map(int,month.split('-')); d=date(y,m,1); return d-timedelta(days=(d.weekday()+1)%7)
def rs(v,W,wfull=None,mode='squeeze'):
    v=np.asarray(v,float)
    if mode=='squeeze' or wfull is None: Wt=W
    else: Wt=wfull   # clip: pixels map onto the full-width time axis, tail missing
    idx=((np.arange(N)+0.5)/N*Wt).astype(int)
    out=np.full(N,np.nan); ok=idx<len(v); out[ok]=v[idx[ok]]; return out
def build(mode='squeeze',verbose=False):
    reads=[]  # dict(date, shot, avg,gust,lull, ...)
    shots={}
    for n,r in R.items():
        _,b,title,_,sel=o[n]
        month,how=readall.month_of(title,sel)
        key=n[11:33].replace(' ','').replace('Screenshot ','')
        if r is None or month is None: shots[key]=dict(month=month,status='fail'); continue
        W=weeks(month); nr=len(r['rows']); nc=len(r['cols'])
        st='ok'; roff=0
        if nc!=7: st='cols%d'%nc
        if nr!=W:
            if nr<W and r['topcut'] and not r['botcut']: roff=W-nr; st+='/bottom-aligned'
            else: st+='/rows%d!=%d'%(nr,W)
        shots[key]=dict(month=month,how=how,status=st,nr=nr,W=W,n=n)
        if 'rows' in st.split('/')[-1] or nc!=7: continue
        fs=first_sunday(month); wfull=np.median([c[1]-c[0] for c in r['cols']])
        steps={i:row_step(n,i,r['cells']) for i in range(nr)}
        for c in r['cells']:
            d=fs+timedelta(days=(c['r']+roff)*7+c['c'])
            e=dict(date=str(d),shot=key,kind=c['kind'],col=c['c'],row=c['r'])
            if c['kind']=='ok':
                Wc=c['W']; md=mode if Wc<0.95*wfull and c['c']==6 else 'squeeze'
                st_,L_=steps[c['r']]; e['step']=st_; e['labels']=L_
                for k in ('avg','gust','lull'): e[k]=rs(c[k],Wc,wfull,md)*((st_ or 10)/10)
                e.update(sp=c['sp'],nl=c['nl'],H=c['H'],W=Wc,narrow=Wc<0.95*wfull,spH=c['sp']/c['H'])
            reads.append(e)
    return shots,reads
if __name__=='__main__':
    shots,reads=build()
    pickle.dump((shots,reads),open('db.pkl','wb'))
    from collections import Counter
    print(Counter(s['status'] for s in shots.values()))
    for k,s in sorted(shots.items()):
        if s['status']!='ok': print(k,s)
    ok=[r for r in reads if r['kind']=='ok']
    print(len(reads),len(ok),Counter(r['kind'] for r in reads))
    print('nl',Counter(r['nl'] for r in ok)); print('spH',Counter(round(r['spH'],2) for r in ok).most_common(12))
    print('narrow',Counter((r['col'],r['narrow']) for r in ok))
