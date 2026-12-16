"""I0503. Isolated Q12 virtual V/O replay with an ordered divisibility projection."""
import csv,ctypes as ct,hashlib,math,sys
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parents[2]
out=folder/'results/ordered-filter'
scanlib=Path(sys.argv.pop())
program=folder/'research/virtual-value/measure.py'
scope={'__file__':str(program)}
exec(compile(program.read_text().split('\nstates=bounds.states(')[0],str(program),'exec'),scope)
bounds,get,codes,rms,heads,multiply=(scope[k] for k in ('bounds','get','codes','rms','heads','multiply'))
ml,cl=scope['ml'],scope['cl']
P,D,B,n=2**64-59,1<<40,1<<16,1024
def read(name):
    return {int(r['layer']):r for r in csv.DictReader((out.parent/f'virtual-value/{name}.csv').open()) if r['arm']=='full'}
def save(name,rows):
    with (out/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def ptr(v):return ct.c_void_p(v.ctypes.data)
reg=read('registration')
old=read('quality')
caps=[]
layers=[]
low=np.empty((28,n,n),np.int16)
for l,x in enumerate(bounds.states(Path(sys.argv[1])/'p1001','p1001')):
    u=32 if l<23 else 16
    b=16 if u==32 else 17
    g=codes(get(l,'input_layernorm'),1024)
    y=rms(x,g,u)
    queries,keys=(heads(l,u,y,r) for r in 'qk')
    mass=np.zeros((16,n,n),np.int32)
    peak=0
    for h in range(16):
        score=queries[h]@keys[h//2].T
        peak=max(peak,ml.put(n,b,ptr(score),ptr(scope['tabs'][b]),ptr(mass[h])))
    v=codes(get(l,'self_attn.v_proj'),4096)
    o=codes(get(l,'self_attn.o_proj'),4096)
    raw=scope['exact'](y,v).reshape(n,8,128)
    numerator=multiply(mass,b,raw,o,1)
    assert int(abs(numerator).max())==int(reg[l]['peak'])
    step=(numerator+D//2)//D
    assert int(abs(step).max())==int(old[l]['output'])
    x1=x+step
    h0,h1=((v0+B//2)//B for v0 in (x,x1))
    r=(numerator+D//2)-D*step
    a=x1-B*h1
    assert -32768<=a.min() and a.max()<32768
    assert abs(x-B*h1).max()<1<<22
    assert np.array_equal(numerator+D//2-r+D*(x-B*h1),D*a)
    low[l]=a
    g=np.ascontiguousarray(g,np.int64)
    V=v.reshape(8,128,n)
    O=o.reshape(n,16,128)
    c=np.zeros(n,np.int64)
    z=np.zeros(n,np.int64)
    assert 128*int(abs(v).max())*int(abs(o).max())<2**38
    for h in range(16):
        mat=np.ascontiguousarray(O[:,h].astype(float)@V[h//2].astype(float))
        cl.caps(ptr(mat),ptr(g),ct.c_int64(u),ct.c_int64(1),ptr(z))
        c+=z
    assert int(c.max())<<b==int(reg[l]['num'])
    row=[]
    for j,p in enumerate(c.tolist()):
        L=p<<b
        T=(L+D//2)//D
        k=(T+B-1)//B
        adj=L+D//2+D*(32768+B*k)
        K=(P-1-adj)//(2*D)
        assert K>0 and 2*D*K+adj<P<=2*D*(K+1)+adj
        row.append(dict(layer=l,channel=j,num=L,step=T,high=k,adjusted=adj,K=K,loose=adj//D))
    assert np.all(abs(h1-h0)<=np.array([r0['high'] for r0 in row]))
    assert np.all(abs(step)<=np.array([r0['step'] for r0 in row]))
    caps.extend(row)
    info=dict(layer=l,sites=x.size,max_gap=peak,peak=int(abs(step).max()),x=int(abs(x1).max()),
       hx=int(abs(h1).max()),delta=int(abs(h1-h0).max()),high_count=int(np.count_nonzero(h1)),
       high_fail=int((abs(h1)>127).sum()),energy=int((x1*x1).sum(1).max()),
       low_ss=int((a*a).sum()),low_peak=int(abs(a).max()),K=min(v['K'] for v in row),
       loose=max(v['loose'] for v in row),low_sha256=hashlib.sha256(low[l]).hexdigest())
    layers.append(info)
    print(l,info['K'],info['hx'],info['high_fail'],flush=True)
save('caps',caps)
save('layers',layers)
assert n*max(r['loose'] for r in caps)**2<P
K=min(r['K'] for r in caps)
scan=ct.CDLL(str(scanlib.resolve())).scan
scan.argtypes=[ct.c_void_p]+[ct.c_int]*5+[ct.c_void_p]*2
scan.restype=None
rows=[]
for b in (256,512,1024,2048,4096,8192,16384):
    w=next(t for t in range(1,b//2+1) if math.comb(b,t)>=2**128)
    for size in (32768,65536,131072,262144):
        m=size//b
        if m<8 or m>1024:continue
        assert n%m==0
        for rep in range(3):
            seed=1013*size+37*b+rep
            z=np.zeros((b,m),np.int64)
            signs=np.zeros(b,np.int64)
            scan(ptr(low),low.size,m,b,w,seed,ptr(z),ptr(signs))
            assert signs.sum()%w==0
            count=low.size//m
            rows.append(dict(b=b,m=m,w=w,rep=rep,seed=seed,sites=low.size,rows=count,
              degree=size-1,bytes=4*size,early=0,terms=low.size*w,
              row_terms=count*w,K=K,peak=int(abs(z).max()),rms=math.sqrt(float((z*z).mean())),
              ok=int(abs(z).max()<=K),digest=hashlib.sha256(z).hexdigest()))
        print(b,w,m,[v['peak'] for v in rows[-3:]],K,flush=True)
save('projections',rows)
