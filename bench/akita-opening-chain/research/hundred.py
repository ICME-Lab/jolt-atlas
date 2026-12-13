"""Interactive comparison bounds and shape counts. No prover or timings."""
from pathlib import Path
import csv, math
from collections import Counter
p=2**64-59
q=p*p
limit=q//2**100
print('d limit',limit)
assert limit==2**28-1
base=Path(__file__).resolve().parents[1]/'results'
with (base/'flashprove-segments.csv').open() as f:
    seg=list(csv.DictReader(f))
with (base/'flashprove-arrays.csv').open() as f:
    zz={r['reader']:int(r['cols'])//2 for r in csv.DictReader(f) if r['array']=='ZZ'}
# FlashProve 11.2-4 worked examples, in policy call order.
calls={'G':([27,27,27,28,27,27,26,26],3,30,19),
       'A':([27,27,26,25],None,29,18),
       'H':([28,28,28,27,27,27],2,31,19)}
counts=Counter(r['kind'][0] for r in seg)
def bits(d): return round(math.log2(q/d),6)
def work(d): return ((d*2**100-1)//q).bit_length()
print('segments',counts,'sum Q',sum(int(r['Q']) for r in seg),'max Q',max(int(r['Q']) for r in seg))
for cap in [None,27,26,22]:
    keys=planes=trees=coords=degree=0
    for name,(vs,small,v,d) in calls.items():
        m=counts[name]
        assert (sum(2**i for i in vs)-1).bit_length()==v
        groups=[(v,d)] if cap is None else [(min(i,cap),8 if j==small else 16) for j,i in enumerate(vs) for _ in range(2**max(0,i-cap))]
        keys+=m*sum(2**i for i,_ in groups)
        planes+=m*sum(32*2**k for _,k in groups)
        trees+=m*len(groups)
        coords+=m*sum(i*(i-1)//2 for i,_ in groups)
        degree+=m*max(2**i-1 for i,_ in groups)
        if cap in (None,27):
            print(name,cap,'trees',len(groups),'max bits',bits(max(2**i-1 for i,_ in groups)),'alpha work',work(2**v-1))
    print('ordinary cap',cap,'keys',keys,'32-plane cells',planes,'trees',trees,'unbatched key coordinates',coords,'sum of segment maxima',degree)
digits=Counter((2*128*x-1).bit_length() for x in zz.values())
print('digits',digits,'sum degrees',sum((2**v-1)*m for v,m in digits.items()))
print('alpha expected trials ordinary',sum(counts[k]*2**work(2**v-1) for k,(_,_,v,d) in calls.items()))
for tau in [128,112,108,105,104,100,96]:
    print('tau',tau,'live ZZ',2*tau*sum(zz.values()),'25 union bits',round(tau-math.log2(25),4),'padded v',Counter(1+(tau-1).bit_length()+(x-1).bit_length() for x in zz.values()))
for v in [27,26]:
    d=(2**v-1)+(2**27-1+2048)
    print('ordinary + digit separate maxima',v,d,bits(d),'remaining units',limit-d)
print('shared first failure max with digit shift',bits(2**27-1+2048))
print('Q 25 sum bits',bits(sum(int(r['Q']) for r in seg)))
d=(2**27-1)+(2**26-1)
print('separate low/high, ordinary cap 27',d,bits(d),'remaining units',limit-d)
print('digit 32-plane cells before/after',25*32*2048,25*32*(1024+256))
print('example partial union with tau=112',-math.log2(d/q+25/2**112))
print('ordinary key reduction',1-18522046464/21474836480,'plane reduction',1-291717120/318767104)
