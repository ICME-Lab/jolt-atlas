"""I0508. Project both states and the incoming normalization on the fixed p1001 V/O test."""
import csv,ctypes as ct,hashlib,math,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'results/guarded-update'
lib=Path(sys.argv.pop())
def shared(subpath,first,last,env):
    src=base/'research'/subpath
    body=src.read_text()
    env['__file__']=str(src)
    exec(compile(body[body.index(first):body.index(last)],str(src),'exec'),env)
v={}
shared('virtual-value/measure.py','import csv','\nstates=bounds.states(',v)
bounds,get,codes,rms,heads,multiply,ml=(v[k] for k in ('bounds','get','codes','rms','heads','multiply','ml'))
def ptr(a):return ct.c_void_p(a.ctypes.data)
def read(name):
    return list(csv.DictReader((out.parent/f'ordered-filter/{name}.csv').open()))
def write(name,rows):
    with (out/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
P,D,B,n=2**64-59,1<<40,65536,1024
limit=2**23-1
old=read('layers')
caps=read('caps')
assert [(int(a['layer']),int(a['channel'])) for a in caps]==[divmod(i,n) for i in range(28*n)]
L=np.array([int(a['num']) for a in caps],np.int64).reshape(28,n)
assert P-int(L.max())-D//2-D*limit==2179707776773652421
def parts(x):
    h=(x+B//2)//B
    lo=x-h*B
    assert abs(h).max()<=127 and -B//2<=lo.min() and lo.max()<B//2
    assert abs(x).max()<2**27
    return h,lo
def stats(x,h):
    s=(x*x).sum(1)
    assert s.max()<=2**56
    return s,np.fromiter(map(math.isqrt,s),np.int64),np.maximum(0,B*abs(h)-B//2)**2
layers=[]
low=np.empty((28,3,n,n),np.int16)
for l,x in enumerate(bounds.states(Path(sys.argv[1])/'p1001','p1001')):
    u=32 if l<23 else 16
    b=16 if u==32 else 17
    g=codes(get(l,'input_layernorm'),1024)
    y=rms(x,g,u)
    queries,keys=(heads(l,u,y,r) for r in 'qk')
    mass=np.zeros((16,n,n),np.int32)
    peak=0
    for j in range(16):
        score=queries[j]@keys[j//2].T
        peak=max(peak,ml.put(n,b,ptr(score),ptr(v['tabs'][b]),ptr(mass[j])))
    raw=v['exact'](y,codes(get(l,'self_attn.v_proj'),4096)).reshape(n,8,128)
    num=multiply(mass,b,raw,codes(get(l,'self_attn.o_proj'),4096),1)
    assert np.all(abs(num)<=L[l])
    step=(num+D//2)//D
    target=x+step
    r=(num+D//2)-step*D
    assert 0<=r.min() and r.max()<D
    h,low[l,0]=parts(x)
    k,low[l,1]=parts(target)
    hy,low[l,2]=parts(y)
    assert hashlib.sha256(low[l,1]).hexdigest()==old[l]['low_sha256']
    assert (peak,int(abs(step).max()))==(int(old[l]['max_gap']),int(old[l]['peak']))
    assert abs(k-h).max()<=127 and abs(step).max()<=limit
    s,a,c=stats(x,h)
    t,d,e=stats(target,k)
    assert int(t.max())==int(old[l]['energy'])
    needed=np.flatnonzero(a+d>limit)
    marked=[]
    tightened=[]
    for i in needed:
        p0,p1=int(s[i]),int(t[i])
        costs=c[i]+e[i]
        for rank,j in enumerate(sorted(np.flatnonzero(costs),key=lambda j:-int(costs[j])),1):
            assert int(c[i,j])<=int(x[i,j])**2 and int(e[i,j])<=int(target[i,j])**2
            p0-=int(c[i,j])
            p1-=int(e[i,j])
            left=math.isqrt(p0)+math.isqrt(p1)
            if left<=limit:
                marked.append(rank)
                tightened.append(left)
                break
        else:marked.append(n)
    margin=P-int(L[l].max())-D//2-limit*D
    raw_limit=(P-1-int(L[l].max())-D//2)//D
    layers.append(dict(layer=l,rows=n,sites=n*n,registered=int(L[l].max()),margin=margin,
      actual=int(abs(num).max()),delta=int(abs(step).max()),hx=int(abs(h).max()),
      hx1=int(abs(k).max()),hy=int(abs(hy).max()),change=int(abs(k-h).max()),
      initial=int((a+d).max()),raw_limit=raw_limit,raw_exceed=int(np.sum(a+d>raw_limit)),
      need=len(needed),marked=sum(marked),max_mark=max(marked,default=0),
      fallback=marked.count(n),after=max(tightened,default=0),endpoints=2*sum(marked),
      joint_sha256=hashlib.sha256(low[l]).hexdigest(),next_sha256=old[l]['low_sha256']))
    print(l,len(needed),sum(marked),margin,flush=True)
assert len(layers)==28
write('layers',layers)
z=dict(lib=lib,ct=ct,hashlib=hashlib,math=math,np=np)
shared('block-filter/scan.py','test=ct.CDLL','\nfor case in dict.',z)
for name,x in [('next',low[:,1].copy()),('pair',low[:,:2].copy()),('joint',low)]:
    for m in (8,16,32,64,128,256,512,1024):
        for trial in range(3):
            z['measure'](f'{name}-{trial}',x,m)
            z['rows'][-1].update(panel=name,trial=trial,extra_bytes=(2 if name=='next' else 4)*sum(a['marked'] for a in layers))
write('projections',z['rows'])
