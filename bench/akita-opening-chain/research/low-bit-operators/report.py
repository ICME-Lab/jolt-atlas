"""I0265. Use the worker's unmodified integer histograms, including padding."""
import csv,json,math,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
if not __debug__:raise RuntimeError('assertions required')
base,out=map(Path,sys.argv[1:])
width=np.fromfile(base/'width.bin',dtype='<u8').astype('i8').reshape(-1,87)
mass=np.fromfile(base/'masses.bin',dtype='<u8').astype('i8').reshape(48,846)
kinds='projection state_g gate up down clipped silu router selected count_projection head state_out gate_r count_gate clamp maximum norm count_norm gap exp slack count_attention'.split()
offsets=[0,13,28,60,76,91,106,122,124,129,133,143,158,174,178,193,194,224,228,248,268,278,282]
aggregates=defaultdict(lambda:np.zeros(87,dtype=object))
elapsed=defaultdict(float)
layers=set()
rare=[]
def collect(name,w):
    block=w[:85].reshape(5,17)
    n=sum(block[0])
    assert n>0 and [*block.sum(1)]==[n,n,n//128,n//1024,n//128]
    assert w[0]==w[33] and w[85]>=n-w[0] and w[86]>=w[85]
    aggregates[name]+=w
i=0
for row in json.loads((base/'width.json').read_text()):
    layer,name,m=row['layer'],row['name'],row['rows']
    rec=width[i:i+m]
    i+=m
    assert rec.shape==(m,87) and rec[:,:17].sum()==math.prod(row['shape'])
    elapsed['trace' if name=='trace' else 'weights']+=row['seconds']
    if name=='trace':
        assert m==282 and rec[:,85].sum()==mass[layer].sum() and layer not in layers
        layers.add(layer)
        for family,lo in [('gate_A',28),('gate_B',29)]:
            for v in rec[lo:60:2]:
                collect(family,v)
        for idx in range(16):
            a,t=rec[29+2*idx],rec[158+idx]
            n=int(a[1:17].sum())
            assert t[1:17].sum()<=n
            if n:rare.append(['gate',layer,idx,n,*map(int,[a[85],a[86],t[85],t[86]])])
        for idx in range(7):
            a,c=rec[2*idx],rec[179+idx]
            flag=rec[2*idx+1 if idx<6 else 178]
            rem=rec[186+idx]
            assert flag[3:17].sum()==0 and flag[85]==flag[86]
            d=int(a[85])-int(c[85])
            dd=int(a[86])-int(c[86])
            assert 0<=int(flag[85])<=d and dd==d*(d+4094)
            if d:rare.append(['clamp',layer,idx,int(flag[85]),d,dd,int(rem[85]),int(rem[86])])
        for k,a,b in zip(kinds,offsets[:-1],offsets[1:],strict=True):
            for j in range(a,b):
                for key in ('trace',k,'plane%03d'%j,'trace'+str(layer%2)):
                    collect(key,rec[j])
    else:
        assert m==1
        for key in ('weights',name,'routedWeights' if name in ('Wgr','Wur','Wdr') else 'otherWeights'):
            collect(key,rec[0])
assert i==len(width) and layers==set(range(48))
with (out/'rare.csv').open('w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('family layer group nonzero_flags slope_l1_or_abs_diff slope_square_or_square_diff residual_l1 residual_square'.split())
    writer.writerows(rare)
bywidth=np.arange(17)
def summary(k):
    w=aggregates[k]
    size,two,group,ring,orbit=w[:85].reshape(5,17)
    n=size.sum()
    def scaled(a):return round(float(a),7)
    def payload(a):return scaled((a@bywidth)/a.sum())
    def frac(a,x):return scaled(a[:x+1].sum()/a.sum())
    assert n%1024==0 and w[0]==w[33]
    return [k,n,int(np.flatnonzero(size)[-1]),scaled(w[0]/n),scaled((two[1:16].sum())/max(1,n-w[0])),
        scaled(w[85]/n),scaled(math.sqrt(w[86]/n)),*[payload(h) for h in (size,group,ring,orbit)],
        *[frac(h,b) for h in (size,ring,orbit) for b in (3,8,11,13)],w[85],w[86],n-w[0]]
with (out/'widths.csv').open('w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('source count max_width zero even_given_nonzero mean_abs rms bits group128_bits ring_bits stride128_bits'.split()+
        [a+'_at_most_'+str(b) for a in ['word','ring','stride'] for b in (3,8,11,13)]+['abs_sum','square_sum','nonzero'])
    for k in sorted(aggregates):
        writer.writerow(summary(k))
        if k in ('trace','weights','routedWeights','otherWeights','exp','gap','clamp','slack','gate_r','norm'):
            print('summary',*summary(k)[:-3])
p=1073692673
q=1073668097
cap=p*q//2//2**31
assert cap==268404737
def report(tag,m):
    return [tag,m.size,int(m.min()),int(m.max()),int((m==0).sum()),int((m<=cap).sum()),int((m<=3*2**36).sum()),
        int((m>cap).sum()*6+((m<=cap)&(m!=0)).sum()*4)]
with (out/'blocks.csv').open('w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('layer blocks minimum maximum zeros at_most_268404737 at_most_206158430208 nonzero_limb_products'.split())
    for k,values in [('all',mass),('even',mass[::2]),('odd',mass[1::2]),*enumerate(mass)]:
        writer.writerow(report(k,values))
        if type(k)==str:print('mass',*report(k,values))
print('device probes',*(f'{k}={v:.6f}s' for k,v in sorted(elapsed.items())))
