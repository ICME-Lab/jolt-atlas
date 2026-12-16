"""Reconstruct all typed spectra with integer counts. Check packing and catalog arithmetic."""
from pathlib import Path
from collections import Counter,defaultdict
from functools import cache
import csv,hashlib,struct

assert __debug__
base=Path(__file__).resolve().parents[2]/'results'
p=base/'spectrum-screen'
def rows(name):
    with (p/(name+'.csv')).open() as f: return list(csv.DictReader(f))
U,L=1<<17,1<<20
fields='words bits terms chunks classes charts'.split()
@cache
def spread(v,r):
    return sum(((v>>i)&1)<<(i*r) for i in range(v.bit_length()))
def length(x): return 2*x.bit_length()-1
def parts(data,kind,r,far):
    if kind!='line':
        yield data,2-(kind=='res' and r==16),r
        return
    for i in range(0,len(data),65536*r):
        q,tail=divmod(min(len(data)-i,65536*r),r)
        if q:
            u=data[i:i+r*q]
            if far: u=[x for j in range(q) for x in u[j::q]]
            yield u,int(q>1),r
        if tail: yield data[i+r*q:i+r*q+tail],int(tail>1),1

h={}
for a in rows('sources'):
    t=a['role']
    if t=='residual': continue
    f=base/'causal-maverick/all/h100'/(('' if t=='low' else t+'-')+'counts-'+a['case']+'.bin')
    raw=f.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==a['sha256']
    u=list(struct.unpack('<131072I',raw))
    n=int(a['M'])
    u[0]+=sum(u[n:])
    h[a['case'],t]=u[:n]
    assert [sum(u[:n]),sum(x>0 for x in u[:n]),max(u[:n])]==[int(a[x]) for x in ('N','active','max')]
plans=defaultdict(dict)
for a in rows('policy'): plans[a['policy']][a['branch']]=a['layout']
values=defaultdict(Counter)
pieces=defaultdict(list)
for a in rows('arms'):
    case,name,kind,mode=(a[x] for x in ('case','branch','kind','layout'))
    seq=h[case,a['role']][int(a['start']):int(a['end'])]
    r=int(mode[4:] if mode.startswith('near') else mode[3:])
    words=bits=terms=chunks=classes=charts=0
    tile=[]
    for u,w,d in parts(seq,kind,r,mode.startswith('far')):
        assert len(u)%d==0
        words+=w*(len(u)//d)
        freq=Counter(zip(*[u[j::d] for j in range(d)],strict=True))
        ranks=sorted((sum(spread(x,d)<<j for j,x in enumerate(key)),cnt,key) for key,cnt in freq.items())
        nz=len(ranks)-int(not ranks[0][0])
        bits+=length(1+nz)
        classes+=nz
        charts+=1
        last=0
        for idx,count,key in ranks:
            if idx:
                assert idx>last
                bits+=length(idx-last)+length(count)
                last=idx
            e=count.bit_count()
            chunks+=e
            terms+=d*e
            for j in range(count.bit_length()):
                if count>>j&1: tile.append((1<<j,w,d,d+sum(key)))
    vals=(words,bits,terms,chunks,classes,charts)
    assert list(vals)==[int(a[x]) for x in fields]
    for policy,plan in plans.items():
        if plan[name]==mode:
            values[case,policy].update(dict(zip(fields,vals,strict=True)))
            if policy in ('terms','metadata'): pieces[case,policy].extend(tile)
for a in rows('joint'):
    k=a['case'],a['policy']
    assert all(int(a[j])==values[k][j] for j in fields)
    assert int(a['subtotal_B'])==16*28*32+(int(a['bits'])+7)//8
    if k in pieces:
        origin=640*1024
        physical=virtual=total=0
        for n,w,d,m in sorted(pieces[k],reverse=True):
            assert (physical+origin)%n==virtual%n==0
            physical+=n*w
            virtual+=n*m
            total+=n*d
        assert physical==int(a['words'])<=384*1024 and total==int(a['M'])
        assert virtual==total+int(a['N'])<=1<<28
        print(*k,'physical',physical,'virtual',virtual,'typed',total)
for a in rows('qwen'):
    n,d,r,b=map(int,[a['T'],a['depth'],a['layout'].lstrip('nearf'),a['width']])
    assert int(a['N'])==448*n*(n-1)//2
    assert d==(L+int(a['N'])-1).bit_length()
    assert int(a['words'])*r==L and int(a['charts'])*(1<<b)==int(a['words'])
    assert int(a['subtotal_B'])==16*d*(d+4)+(int(a['bits'])+7)//8
for a in rows('catalog'):
    m,d,u,s,b,h,*rest=map(int,a['geometry'].split('/'))
    assert int(a['digits'])==m*d*s*b*h
    assert int(a['partials'])==m*b*u and int(a['responses'])==d*s*h
    assert int(a['source_B'])==2*m*(1<<int(a['vars']))
print('checked',len(rows('arms')),'typed layouts,',len(rows('qwen')),'Q10 totals,',len(rows('catalog')),'catalog rows')
