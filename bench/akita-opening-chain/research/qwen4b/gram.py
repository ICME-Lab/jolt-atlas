"""I0650. Certify only the heads missed by per-channel ceilings."""
import csv,math,itertools
import numpy as np
import integer as dec
from single import save,bits,out,bf,cauchy
from trajectory import src,sha
def read(k):return list(csv.DictReader((out/(k+'4.csv')).open()))
def ceilroot(n):
    r=math.isqrt(n)
    return r+(r*r<n)
J=dec.J;L=ceilroot(J)
rows=[];plans={(r['arm'],int(r['layer']),r['projection']):r for r in read('wordplan')}
allheads=read('wordheads')
assert len(allheads)==4320
for i,block in itertools.groupby(allheads,lambda r:int(r['layer'])):
    lost=[r for r in block if r['covered']=='0']
    if not lost:continue
    d={k:bf(b,shape) for k,shape,b in src(i,lambda k:k=='input_layernorm.weight' or k in
       ['self_attn.'+t+'_proj.weight' for t in ('q','k')])}
    for (key,method),grp in itertools.groupby(lost,lambda r:(r['projection'],r['arm'])):
        v=d['self_attn.'+key+'_proj.weight']*d['input_layernorm.weight'].astype(float)
        dec.arm=method
        if method=='g26':
            z,_=dec.packed(v)
            e=np.zeros(len(v),dtype='<i8')
        else:z,e=dec.output_words(v)
        check=plans[method,i,key]
        assert sha(z)==check['weight_sha256'] and sha(e)==check['exp_sha256']
        for r in grp:
            j=int(r['head'])
            w=z[128*j:128*j+128]
            a=1<<e[128*j:128*j+128]
            assert int(((a*((cauchy(w,J)+32768)>>16))**2).sum())==int(r['energy'])
            x=w*a[:,None]
            assert int(abs(x).max())**2*2560<2**63
            diag=(x*x).sum(1)
            # Cauchy bounds every absolute partial sum by the largest diagonal.
            assert diag.max()<2**53
            y=x.astype(float)
            gram=(y@y.T).astype('<i8')
            assert np.array_equal(np.diag(gram),diag) and np.array_equal(gram,gram.T)
            assert np.array_equal(x[::31]@x.T,gram[::31])
            f=sum(int(g)**2 for g in gram.ravel())
            C=ceilroot(f);radius=(ceilroot(L*L*C)+65535)//65536
            add=(ceilroot(int(a@a))+1)//2
            root=math.isqrt(32*(radius+add)**2+4295)
            assert L*L*C<=(65536*radius)**2 and int(a@a)<=(2*add)**2
            rows.append(dict(layer=i,projection=key,arm=method,head=j,L=L,gram_squared=f,C=C,
                radius=radius,rounding=add,before=r['root'],after=root,covered=int(root<16776961),gram_sha256=sha(gram)))
assert len(rows)==sum(int(r['covered'])==0 for r in allheads)
save('wordgram4',rows)
for arm in ('g26','row','head'):
    b=[r for r in rows if r['arm']==arm]
    print(arm,len(b),sum(r['covered'] for r in b),max((r['after'] for r in b),default=0))
