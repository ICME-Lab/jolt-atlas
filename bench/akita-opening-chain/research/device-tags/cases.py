"""Public schedules for I0213 and I0214."""
from struct import pack

Q = (2**64-59)**2
cases = {}
def add(key, n, d, axes=0, size=0, panels=None, pole=0):
    cases[key] = n, d, axes, size, panels, pole

for w in [1,2,4]:
    add(f'w{w}',6,254803968 if w==1 else 2**28//w-1)
for g in [1,4,7,14,28]:
    add(f'g{g}',g,(28//g << 23)+65536,pole=1)
for name,n in [('input',1024),('model',9510),('time',1024),('slots',719)]:
    add(name,n,n)
    add(name+'-a',n,1)
    axes=(n.bit_length()+1)//2
    add(name+'-t',3*axes,axes,axes,n)
for w in [1,2,4]:
    add(f'count{w}',255*w,255*w,panels=5*w)
    add(f'count{w}-a',255*w,17,panels=5*w)
add('count-t',39,13,panels=0)

def price(d, goal):
    return max(0,((d<<goal)//Q).bit_length())

def masses(w,section):
    limit=256//w
    if section=='qa':
        return [(min(limit,231-j*limit)+(12 if p==0 and j==w-1 else 0))<<20
                for p in range(4) for j in range(w)]
    assert section=='stage'
    return [min(limit,228-j*limit)<<20 for j in range(w)]

def counts(m):
    # Half the mass goes to zero. The rest alternates over even and odd rows.
    a=m//65536-1
    assert m%65536==0 and a>0
    return pack('<II',a+m//2,1)+pack('<II',a,1)*32767
