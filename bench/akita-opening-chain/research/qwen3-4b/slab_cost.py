"""Storage and wire counts for high-point batching of reflected attention blocks.
Exclude all other application stages, the extra diagonal, native openings and hash costs.
"""
import csv
from pathlib import Path
import sys

def direct(d):
    return 6+sum(2*j+3 for j in range(1,d))

def upper(k,d):
    return 2+3*k+sum(2*(k+j)+3+(j==0) for j in range(d))

def local(d,c):
    # Send the mixed pair per slab plus one extra endpoint field for the first round.
    return 2+sum(2*i+3+(i==d-c) for i in range(d-c,d))

def counts():
    for n in [1024,4096,8192,16384,32768]:
        volume=1152*n*n//2
        diagonal=1152*(n//2)
        d=min(28,(n*n//2*128).bit_length()-1)
        if n*n//2>2**d:continue
        heads=(1<<d)//(n*n//2)
        slabs=1152//heads
        k=(slabs-1).bit_length()
        assert slabs*heads==1152 and slabs<<d==volume
        for c in range(4,15):
            # Stored Q, grouped K, one projected value, slope, intercept and int32 shift.
            state=2*n*(1152+288)*128+52*1152*n
            hist=(2**k)*2**17*16
            top=64*(2**(d+k-c))
            local_mem=64*(2**d)
            yield dict(positions=n,sites=volume,extra_diagonal=diagonal,heads=heads,
                       slabs=slabs,k=k,d=d,cut=c,state=state,signed_hist=hist,
                       upper=top,local=local_mem,direct_wire=slabs*direct(d)*16,
                       shared_wire=upper(k,d)*16,cut_wire=(upper(k,d-c)+slabs*local(d,c))*16)

if __name__=='__main__':
    rows=list(counts())
    with Path(sys.argv[1]).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
