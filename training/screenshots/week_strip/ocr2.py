import json,os,subprocess,re
from PIL import Image, ImageOps
from multiprocessing import Pool
D=os.path.expanduser('~/mnt/Desktop/')
MONTHS='January February March April May June July August September October November December'.split()
def ocr(c,p,psm):
    c=c.resize((c.width*2,c.height*2),Image.LANCZOS); c.save(p)
    return subprocess.run(['tesseract',p,'-','--psm',psm],capture_output=True,text=True).stdout
def f(nb):
    n,b=nb
    y0,y1,x0,x1=b
    im=Image.open(D+n).convert('L')
    p='ocr/'+re.sub(r'\W','_',n)
    t=ocr(im.crop((max(0,x0-90),max(0,y0-150),x0+230,max(40,y0-92))),p+'_t.png','7')
    m=re.search(r'('+'|'.join(MONTHS)+r')\s*(20\d\d)',t)
    # selected-day header below the grid
    t2=ocr(im.crop((x0,y1+10,x1,min(im.height,y1+140))),p+'_d.png','6')
    m2=re.search(r'(\w+day),?\s+(\w+)\s+(\d+),?\s+(20\d\d)',t2)
    return n,b,(m.group(1),m.group(2)) if m else None,t.strip()[:40],m2.groups() if m2 else None
if __name__=='__main__':
    g=json.load(open('grid.json'))
    with Pool(4) as p: out=p.map(f,g,chunksize=2)
    json.dump(out,open('ocr2.json','w'))
    for n,b,m,t,m2 in sorted(out): print(n[11:33].replace(' ',''),b[:2],m, '' if m else repr(t),m2)
