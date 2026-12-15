import pickle,os,subprocess,re,json
from PIL import Image, ImageOps
from multiprocessing import Pool
D=os.path.expanduser('~/mnt/Desktop/')
R=pickle.load(open('rd2.pkl','rb'))
def f(n):
    r=R[n]
    if r is None: return n,None
    im=Image.open(D+n).convert('L'); x0=r['cols'][0][0]; out=[]
    tag=re.sub(r'\W','_',n)
    for i,(ra,rb) in enumerate(r['rows']):
        c=im.crop((max(0,x0-64),ra-10,x0-3,rb+10))
        c=c.resize((c.width*4,c.height*4),Image.LANCZOS); c=ImageOps.autocontrast(c)
        p=f'ax/{tag}_{i}.png'; c.save(p)
        t=subprocess.run(['tesseract',p,'-','--psm','6','-c','tessedit_char_whitelist=0123456789'],capture_output=True,text=True).stdout
        out.append([int(x) for x in re.findall(r'\d+',t)])
    return n,out
if __name__=='__main__':
    with Pool(4) as p: out=p.map(f,list(R),chunksize=2)
    json.dump(out,open('axis.json','w'))
    from collections import Counter
    c=Counter(tuple(l) for n,o in out if o for l in o)
    for k,v in c.most_common(60): print(v,k)
