"""Count actual low and high range sites in the Maverick shifted products."""
import csv,hashlib,sys
from pathlib import Path
from collections import Counter,defaultdict
from integer_model import Parameters
if not __debug__:raise RuntimeError("checks require assertions")
pub=Path(__file__).resolve().parents[2]/'results/maverick-products/h100'
out=Path(sys.argv[1])
checks={k:h for h,k in map(str.split,(pub/'inputs.sha256').read_text().splitlines())}
for k in ['policy.txt','KL.bin']:assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==checks[k]
p=Parameters.read('policy.txt')
params={s.split()[0]:int(s.split()[1]) for s in Path('policy.txt').read_text().splitlines()
        if s and s.split()[0] in 'hq hv ho hgD huD hdD hr'.split()}
records=[]
for l,k in enumerate(p.layers):
    moe=p.has_experts(l)
    f=p.fe if moe else p.f
    def site(op,n,shift,code):
        h=params[code]
        assert 1<=shift<=16+8*h
        records.append((op,l,n*p.T*24,shift,h))
    site('Q',p.dq,k.kq,'hq')
    site('K',p.dkv,k.kk,'hq')
    site('V',p.dkv,k.kv,'hv')
    site('O',p.d,k.ko,'ho')
    site('G',f,k.kg,'hgD')
    site('U',f,k.ku,'huD')
    site('D',p.d,k.kd,'hdD')
    if moe:
        site('R',p.NE,k.kr,'hr')
        site('GR',p.fe,k.kgR,'hgD')
        site('UR',p.fe,k.kuR,'huD')
def save(name,fields,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields.split())
        w.writerows(rows)
save('sites.csv','site layer cells shift reference_bytes_per_cell',records)
counts=Counter()
by_site=defaultdict(Counter)
for op,l,n,k,h in records:
    counts[k]+=n
    by_site[op][k]+=n
assert sum(counts.values())==62290263552-24*202048-24*24*1024*p.d
for op,q in by_site.items():print(op,'min max',min(q),max(q),'occurrences',sum(q.values()))
print('total',sum(counts.values()),'reference allocated high bytes',sum(n*h for op,l,n,k,h in records))
def price(records,b):
    low=high=bits=padded=0
    lengths=Counter()
    for op,l,n,k,h in records:
        j=max(k-b,0)
        lengths[min(k,b)]+=n
        low+=n
        if j:
            lengths[j]+=n
            high+=n
            bits+=n*j
            padded+=n*((j+7)//8)
    assert sum(lengths.values())==low+high
    table=sum(1<<j for j in lengths)
    return (b,low,high,bits//8,padded,max(max(k-b,0) for op,l,n,k,h in records),low+high,
            len(lengths),table,max(lengths))
for label,rec in [('all',records),('qk',[row for row in records if row[0] in ['Q','K']]),
                  ('block0',[row for row in records if row[1]<2])]:
    rows=[price(rec,b) for b in range(12,29)]
    save(label+'.csv','b low high packed_high_B aligned_high_B max_high_bits range_occurrences distinct_widths table_rows max_width',rows)
    print(label,'b=16',rows[4])
    print(label,'b=20',rows[8])
print('raw low planes',2*24*1024*128,'field bytes',2*24*1024*128*16,'per slot transcript',17*2*16)
