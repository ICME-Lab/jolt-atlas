"""Count query multiplicities in every dyadic rectangle. Run from the repository root."""
import csv
import math
from pathlib import Path
import struct
import sys

root=Path(__file__).resolve().parents[2]/'results/qwen3-4b'
dest=root/('run'+sys.argv[1])
H=36*32
lengths=[1024,4096,8192,16384]
units=[4096,32768]


def read(path):
    for s in path.read_text().splitlines():
        if s:
            yield s.split()


def hashes(rows):
    return {tuple(a) for a in rows if a[0] in ('prefix','check') and a[3]=='0'}


def save(name, data):
    with (dest/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)


hot={}
found={}
bottom={}
test=list(read(dest/'support.log'))
ref=hashes(read(root/'run106/long.log'))
assert len(ref)==8*37 and hashes(test)==ref
for name,*args in test:
    if name=='hot':
        mode,n,x,y=map(int,args)
        p=2**64-59
        q,r=divmod(n,32)
        assert n==2**22+13
        assert x==(-n-496*q-r*(r-1)//2)%p and y==(-n-987654321*n*(n-1)//2)%p
        hot[mode]=(x,y)
    if name=='timing':
        assert args[4]=='0'
    if name=='chunk':
        n,u,l,b,*data=map(int,args)
        assert len(data)==16 and (n,u,l,b) not in found
        found[n,u,l,b]=data
    if name=='bottom':
        n,u,m,c,f=map(int,args)
        bottom[n,u]=m,c,f
assert set(hot)=={0,1,2} and len(set(hot.values()))==1
groups={(int(g['n']),int(g['mass'])):g for g in
        csv.DictReader((root/'run106/groups.csv').open()) if int(g['width'])==1}
assert set(groups)==set(bottom)

tau=64*math.sqrt(128)*(26/16)**2
pin=Path('qwen3-4b-proof/demo/device.reg').read_bytes()
rows=[]
total=[]
by_width=[]
for u in units:
    lut=[math.floor(u*math.exp(-i/tau)+0.5) for i in range(1<<17)]
    if u==4096:assert tuple(lut)==struct.unpack_from('<131072h',pin,287472)
    alphabet={(e,f-e) for e,f in zip(lut,[u+1]+lut) if f}
    assert min(d for e,d in alphabet)>=0 and max(d for e,d in alphabet)<32
    arities=[]
    for j in range(14):
        allowed={(e,d) for e,d in alphabet if (e<<j)<=u}
        arities.append((len(allowed),max(d for e,d in allowed)))
    for n in lengths:
        g=groups[n,u]
        active=int(g['active'])
        tail,c,f=bottom[n,u]
        assert c==round(H*n*float(g['mean_candidates'])) and f==round(H*n*float(g['fallback']))
        start=len(rows)
        for l in range(8):
            w=n>>(l+1)
            pack=min(65536//w,(1<<28)//(w*w))
            capacity=pack*w*w
            assert H*n%(2*w*pack)==0
            for b in range(H*n//(2*w*pack)):
                *hist,distinct,m=found.pop((n,u,l,b),[0]*16)
                chunks=sum(hist)
                assert m==sum(a<<j for j,a in enumerate(hist))<=capacity
                assert 0<=distinct<=chunks<=m and not any(hist[w.bit_length():])
                direct=2*m+len(alphabet)*m.bit_length()
                full=m+3*chunks
                inc=m+2*chunks
                mixed=m+chunks
                coarse=m+chunks
                for j,k in enumerate(hist[:w.bit_length()]):
                    codes,d=arities[j]
                    bits=k.bit_length()
                    inc+=d*bits
                    labels=min(2*k,k+d*bits,codes*bits)
                    mixed+=labels
                    coarse+=min(2*k,k+arities[0][1]*bits,len(alphabet)*bits)
                assert mixed<=min(full,inc,coarse)
                rows.append(dict(mass=u,n=n,level=l,batch=b,width=w,records=m,runs=distinct,
                    chunks=chunks,direct=direct,full=full,inc=inc,mixed=mixed,coarse=coarse,
                    hybrid=min(direct,mixed),key_query=m+chunks,
                    dense=capacity,meta=4*w.bit_length(),**{'c'+str(j):a for j,a in enumerate(hist)}))
        part=rows[start:]
        add=lambda name:sum(x[name] for x in part)
        assert add('records')+tail==active
        tri=H*n*(n//256+1)//2
        assert add('dense')+tri==int(g['cells']) and tail<=tri
        words=add('records')*2
        total.append(dict(n=n,mass=u,active=active,tail=tail,tri=tri,batches=len(part),
            **{k:add(k) for k in ['records','runs','chunks','key_query','direct','full','inc','mixed','coarse','hybrid','meta']},
            direct_meta=4*len(part),read_ratio=add('key_query')/words,
            mixed_ratio=add('mixed')/add('direct'),hybrid_ratio=add('hybrid')/add('direct'),
            win=sum(x['mixed']<x['direct'] for x in part)))
        for j in range(14):
            ks=[x['c'+str(j)] for x in part if (1<<j)<=x['width']]
            codes,d=arities[j]
            if ks:by_width.append(dict(n=n,mass=u,t=1<<j,chunks=sum(ks),records=sum(ks)<<j,
                codes=codes,delta=d,full=sum(2*k<=min(k+d*k.bit_length(),codes*k.bit_length()) for k in ks),
                runs=sum(codes*k.bit_length()<min(2*k,k+d*k.bit_length()) for k in ks)))
assert not found
save('cost',total)
save('widths',by_width)
save('batches',rows)
for r in total:
    print(*(r[k] for k in ['mass','n','records','chunks','read_ratio','mixed_ratio','hybrid_ratio','win','batches']))
