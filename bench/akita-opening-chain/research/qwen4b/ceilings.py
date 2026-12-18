"""I0650. Price the old root directory at the registered 4B weights."""
import csv,math,sys
import numpy as np
import integer as dec
from single import cauchy,save,bits,out,bf,stat
from trajectory import src,sha
assert len(sys.argv)==5
J=dec.J
def bound(z):
    v=cauchy(z,J)
    return (v+32768)>>16
def weighted(v,e,record):
    dec.arm=record
    if record=='g26':
        z,s=dec.packed(v)
    else:
        z,e=dec.output_words(v)
        assert stat(z)[2]==0 and bound(z).max()<=32767
    return z,e
rows=[];plan=[]
for i in range(36):
    d={k:bf(b,shape) for k,shape,b in src(i,lambda k:k=='input_layernorm.weight' or k in
        ['self_attn.'+t+'_proj.weight' for t in dec.bases])}
    for key in dec.bases:
        v=d['self_attn.'+key+'_proj.weight']*d['input_layernorm.weight'].astype(float)
        for method in ('g26','row','head'):
            z,e=weighted(v,np.zeros(len(v),dtype='<i8'),method)
            zmax=bound(z)
            b=zmax<<e
            assert e.max()<=7
            plan.append(dict(layer=i,projection=key,arm=method,max_code=int(zmax.max()),
                weight_sha256=sha(z),exp_sha256=sha(e),exp_max=e.max(),cap=b.max(),
                # Equal factors inside each 128-output block commute with energy after summation.
                mixed_heads=(np.ptp(e.reshape(-1,128),axis=1)>0).sum(),
                high=np.count_nonzero(b>32767),
                exp_bits=int(e.max()).bit_length()*len(e)))
            if key=='v':continue
            for head,a in enumerate(b.reshape(-1,128)):
                assert max(a)<=2**25
                sq=int(a@a)
                h=math.isqrt(32*sq+4295)
                # Check the first containing band independently.
                m=1
                while 128*h>1+131070*m:m*=2
                rows.append(dict(layer=i,projection=key,arm=method,head=head,maximum=a.max(),
                    energy=sq,root=h,d=128*h,m=m,covered=int(h<16776961)))
    if i%4==3:print(i+1,max(t['root'] for t in rows),sum(1-t['covered'] for t in rows),flush=True)
assert len(rows)==3*36*40
save('wordheads4',rows);save('wordplan4',plan)
