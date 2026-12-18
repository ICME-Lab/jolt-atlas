"""Logical storage bounds for fixed-label runs. Run from the repository root."""
import csv
import math
from pathlib import Path
import struct

root = Path(__file__).resolve().parents[2]/'results/qwen3-4b'
dst = root/'scatter'
dst.mkdir(exist_ok=True)
H = 36*32
GAP = 1 << 17
pin = Path("qwen3-4b-proof/demo/device.reg").read_bytes()
offset = 48 + 2*2560 + 48*36 + 2*256*36 + 2*128*1024
table = struct.unpack_from('<131072h', pin, offset)
groups = list(csv.DictReader((root/'run106/groups.csv').open()))


def save(name, rows):
    with (dst/(name+'.csv')).open('w') as f:
        w = csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def choices(mass):
    tau = 64*math.sqrt(128)*(26/16)**2
    x = tuple(math.floor(mass*math.exp(-g/tau)+0.5) for g in range(GAP))
    if mass==4096:
        assert x==table
    pairs = {(u,v-u) for u,v in zip(x,(mass+1,)+x) if v}
    assert min(d for u,d in pairs)>=0
    radices = [0]+[1<<j for j in range(1,mass.bit_length())]
    for radix in radices:
        codes = set()
        for u,d in pairs:
            q = u if not radix else (u//radix)*radix
            pieces = [(u,d)] if not q or q==u else [(q,d),(u-q,0)]
            assert all(a or b for a,b in pieces)
            assert (sum(a for a,b in pieces),sum(a+b for a,b in pieces))==(u,u+d)
            codes.update(pieces)
        yield dict(mass=mass,first_zero=x.index(0),delta=max(d for _,d in pairs),
                   pairs=len(pairs),radix=radix,codes=len(codes),
                   extra_per_row=mass//(radix+1) if radix else 0)


def panels(mass, n, active, cells, cuts):
    # At each level, each remaining diagonal square contributes exactly
    # its lower-left rectangle. The bottom triangles stay dense.
    widths = [n >> j for j in range(1,cuts+1)]
    w = widths[-1]
    assert w>=4 and not (w&(w-1))
    rectangles = [(s, H*n//(2*s)) for s in widths]
    off = sum(s*s*num for s,num in rectangles)
    diag = H*n*(w+1)//2
    assert off+diag==cells
    count = sum(num for s,num in rectangles)
    lower,upper = max(0,active-diag),min(active,off)
    # One global genuine-key histogram. A different pole budget may need
    # multiple independent such histograms.
    count_bits = off.bit_length()
    count_words = count_bits*GAP
    for c in plans[mass]:
        # An inclusive endpoint can equal the capacity. The length itself
        # is public per rectangle here. Repeated records require two slots.
        copies = 1+int(c['extra_per_row']>0)
        bits = sum(num*(copies*s*s).bit_length() for s,num in rectangles)
        endpoints = c['codes']*bits
        more = min(upper, H*n*c['extra_per_row'])
        records = upper+more
        yield dict(n=n,cuts=cuts,bottom=w,rectangles=count,off=off,diag=diag,
                   active_lo=lower,active_hi=upper,**c,extra_hi=more,
                   addresses_hi=records,query_and_key_reads_hi=2*records,
                   cut_words=endpoints,hist_words=count_words,length_bytes=4*count,
                   list_bytes_hi=4*records+2*endpoints,
                   dense_tree=off,weighted_tail=diag)


plans = {m:list(choices(m)) for m in (4096,32768)}
save('classes',[c for rows in plans.values() for c in rows])
rows,block = [],[]
for g in groups:
    mass,n,b,total,live,ng = (int(g[k]) for k in
        ('mass','n','width','cells','active','query_blocks'))
    if b==1:
        for depth in range(1,n.bit_length()-2):
            rows.extend(panels(mass,n,live,total,depth))
    if b==4:
        dia = H*n*(b+1)//2
        # Every key meets one diagonal block of four queries.
        lo,hi = max(0,ng-H*n),min(ng,(total-dia)//b)
        block.append(dict(mass=mass,n=n,causal=total,diagonal=dia,groups=ng,
                          strict_lo=lo,strict_hi=hi,paid_lo=b*lo+dia,paid_hi=b*hi+dia,
                          ordinal_bits_hi=(32+17*b)*hi,unpacked_bytes_hi=(4+4*b)*hi))
save('blocks',block)
save('panels',rows)
best = []
for r in rows:
    if r['mass']==4096 and r['cuts'] in (2,4,6,8,10,12):
        if r['radix']==0:
            subset = [s for s in rows if (s['mass'],s['n'],s['cuts'])==(4096,r['n'],r['cuts'])]
            b = min(subset,key=lambda s:s['list_bytes_hi'])
            best.append(dict(**b,exact_bytes_hi=r['list_bytes_hi']))
            print(r['n'],r['cuts'],b['radix'],b['codes'],
                  *[round(x/2**30,3) for x in (b['list_bytes_hi'],r['list_bytes_hi'])])
save('shortlist',best)
