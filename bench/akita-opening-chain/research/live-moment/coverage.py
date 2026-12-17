"""I0555 and I0556. Combine public per-clock cutoffs with the replayed screens."""
import csv,math
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'results/live-moment'
def read(f):
    with (out/f).open() as fp:return list(csv.DictReader(fp))
inc={r['clock']:int(r['inc']) for r in read('../prime-innovation/integer.csv')}
def cutoff(gain,mass):
    # (2^32-7)^2 d^2 >= B^2 A 128 (4096g+1/2)^2
    x=65536**2*mass*128*(2*4096*gain+1)**2
    y=4*(2**32-7)**2
    return math.isqrt((x-1)//y)+1
def key(r):return (r['clock'],r['pattern'],r['arm'],r['gain'])
assert inc['jump']==16<<32 and inc['unit']>1<<32
# The within-cycle phase table is monotone after including the carry.
# Unit increments cover at least one full turn. For jump, e advances 16
# and s=257 exactly. Compare upper fixed points of the ceiling recurrence.
mass={'unit':2*511**2,'jump':(257**2*2**16+65534)//65535}
assert mass['jump']==257**2+((mass['jump']+65535)//65536)
miss=read('exceptions.csv')
rows=[]
for r in read('moments.csv'):
    g,k=int(r['gain']),r['clock']
    d0=int(r['dmin'])
    # On rows where the value test missed, use all nonzero d listed by
    # the replay. On the remaining rows the value test suffices.
    a=[int(x['d']) for x in miss if key(x)==key(r) and x['zero']=='0' and x['value']=='1']
    assert len(a)==int(r['whole_nz'])
    q=cutoff(g,mass[k]) if k in mass else 0
    left=sum(not q or x<q for x in a)
    need=(int(r['state_nz'])>0 or int(r['state'])>int(r['whole'])-len(a)) and (not q or d0<q)
    # For the optional per-head policy the zero charge also has to
    # reflect the absence of the value bound when the moment is omitted.
    zeros=int(r['whole'])-len(a)
    optional_zeros=zeros if need else int(r['state'])-int(r['state_nz'])
    if q and d0>=q:optional_zeros=0
    rows.append(dict(clock=k,pattern=r['pattern'],arm=r['arm'],gain=g,
        cutoff=q,first=d0,nonzero_value_misses=len(a),minimum=min(a,default=''),
        nonzero_left=left,zero_left_at_most=zeros,optional_zeros=optional_zeros,
        charge_value=int(need)))
with (out/'bounds.csv').open('w') as fp:
    w=csv.DictWriter(fp,rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
assert sum(int(r['nonzero_left']) for r in rows)==0
for k in inc:
    for g in (1,16):
        rr=[r for r in rows if r['clock']==k and r['gain']==g]
        print(k,g,len(rr),rr[0]['cutoff'],min((r['minimum'] for r in rr if r['minimum']),default='-'),
            sum(r['nonzero_value_misses'] for r in rr),sum(r['zero_left_at_most'] for r in rr),sum(r['charge_value'] for r in rr),sum(r['optional_zeros'] for r in rr))
