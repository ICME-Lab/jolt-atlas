"""Match the two isolated catalogs in model-mask/price.py with actual admissible shapes."""
import csv
from functools import cache
from pathlib import Path
import subprocess
import sys
from screen import write

plain, pinned, out = map(Path,sys.argv[1:])
prior = Path(__file__).resolve().parents[2]/"results/model-mask/catalog.csv"
with prior.open() as f:
    archive = {(int(r["pinned"]),int(r["bits"]),int(r["n"]),int(r["count"])):r
               for r in csv.DictReader(f)}
raw, pairs = [],[]
fields = "digits partials packed images responses first recursive setup commitment_B payload_B catalog_B".split()


@cache
def price(pin,b,n,k):
    result = subprocess.run([pinned if pin else plain,str(b),str(n),str(k)],
                            capture_output=True,text=True,check=True)
    line, = csv.reader(result.stdout.splitlines())
    assert line[:4]==["trace","1",str(n),str(k)]
    row = dict(index=len(raw),pinned=pin,bits=b,n=n,count=k,
               **dict(zip(fields,map(int,line[4:-1]),strict=True)),geometry=line[-1])
    m,D,_,P,H,d,l,h,_,_ = map(int,line[-1].split("/"))
    assert D*P*H==1<<n and k==m and row["digits"]==k*d*(1<<n) and row["images"]==k*h*D*H
    if pin:
        assert d==1 and l==16
    rec = archive.get((pin,b,n,k))
    if rec:
        assert all(str(row[v])==rec[v] for v in fields+["geometry"])
    raw.append(row)
    return row,D,P,H,h


for b in (12,13,14):
    W = price(0,b,24,36)[0]
    for s in (7,8,9):
        m,R = 1<<s,16
        Z,D,P,H,h = price(1,16,24+4-s,72)
        assert D%R==0
        logT = s+(D*H).bit_length()-1+(h-1).bit_length()
        for pin in (0,1):
            T = price(pin,16,logT,144)[0]
            a = dict(bits=b,m=m,t_pinned=pin,W=W["index"],Z=Z["index"],T=T["index"],
                     direct_B=2*36*2**24,product_B=2*Z["digits"],images_B=8*36*m*D*H*h,
                     padded_B=8*36*2**logT,disclosure_B=8*Z["images"])
            assert a["images_B"]*P==8*36*2**24*h*R and a["product_B"]==4*36*2**24*R//m
            for key in fields:
                a["direct_"+key] = W[key]
                a["pair_"+key] = T[key]+Z[key]
            a["packet_B"] = a["disclosure_B"]+a["pair_payload_B"]
            pairs.append(a)
            print(b,m,pin,a["direct_first"],a["pair_first"],a["direct_recursive"],
                  a["pair_recursive"],a["packet_B"],flush=True)
write(out/"catalog.csv",raw)
write(out/"cost.csv",pairs)
