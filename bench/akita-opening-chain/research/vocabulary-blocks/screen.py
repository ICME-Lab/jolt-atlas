"""I0563. All fixed queries and ID-specific thresholds under three public lists."""
import csv,ctypes as ct, gc, hashlib,json,math,sys
from pathlib import Path
import numpy as np
import mlx.core as mx
base=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(base/'research/folded-prefix'),str(base.parent)]
import registered as reg
import qwen_fixed as qwen
root,data,work,out=map(Path,sys.argv[1:])
def read(f):return list(csv.DictReader((out.parent/f).open()))
raw=reg.read(root)
def sha(v):return hashlib.sha256(v).hexdigest()
def i32(a):return np.ascontiguousarray(a,dtype='<i4')
def mem(*arrays):
    assert all(a.flags.c_contiguous for a in arrays)
    return [a.ctypes.data for a in arrays]

V=151936
B=1<<20
W=raw('model.embed_tokens')
wi=np.empty((V,1024),'<i2')
for j in range(0,V,2048):wi[j:j+2048]=reg.grid(W[j:j+2048],10)
del W
meta=read('head-images/qwen.csv')[0]
assert sha(wi)==meta['digest']
gamma=reg.grid(raw('model.norm'),10)
assert int(abs(gamma).max())==15680
R2=np.einsum('ij,ij->i',wi,wi,dtype=np.int64)
R=i32([math.isqrt(int(x)-1)+1 if x else 0 for x in R2])
assert np.all(R.astype(np.int64)**2>=R2) and R.max()<4096
print('model',wi.min(),wi.max(),R.min(),R.max())
mx.set_cache_limit(512<<20)
w=mx.array(wi.astype(np.int32))
W=w.astype(mx.float32).T
mx.eval(w,W)
lib=ct.CDLL(str(work/'scan.dylib'))
lib.census.argtypes=[ct.c_int]+[ct.c_void_p]*9
lib.exact.argtypes=[ct.c_int]+[ct.c_void_p]*5
lib.census.restype=lib.exact.restype=None
scales=[j*(1<<17) for j in range(2,9)]
arms=['full','rank','cap']
names='center negative high extra unknown residual_high pass4 pass8 pass16 pass32 pass64 pass128 groups flags squares tests'.split()
panel=(data.parent/'answer-proof/fixed.json').read_bytes()
assert sha(panel)=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
stamp=sha(Path(__file__).read_bytes()+Path(__file__).with_name('scan.cpp').read_bytes()+panel)
def run(i,item,p,s,ref):
    seq=(p+s)[:-1]
    known=np.zeros(V,'u1')
    known[seq]=1
    n=len(s)
    v=np.load(data/f'row-{i}.npz')
    ids,z,policy=v['ids'],v['z'],v['policy']
    assert item==int(ref['item']) and sha(np.stack([ids,z],axis=2).astype('<i4'))==ref['leaders_sha256']
    assert sha(policy)==ref['certificate_sha256'] and ids.shape==(n,20)
    h=v['h'].astype(np.int64)
    assert h.shape==(n,1024) and np.max((h*h).sum(1))<=32786**2
    y=h*gamma
    assert int((y*y).sum(1).max())<=264282852576870400
    ns=i32(np.stack([np.full(n,20),policy[:,3],policy[:,5]],axis=1))
    last=np.take_along_axis(z,ns-1,axis=1)
    lim=last.copy()
    lim[:,2]=policy[:,6]
    T=np.minimum(lim,last-1).astype(np.int64)*B+B//2-1
    assert 0<T.min() and T.max()<1<<40
    result=np.zeros((len(scales),n,3,len(names)),np.int64)
    tapped=np.zeros((len(scales),3,V),'u1')
    y32=mx.array(i32(y))
    for lo in range(0,n,64):
        a=slice(lo,lo+64)
        count=len(y[a])
        reference=np.array(qwen.dot(y32[None,a],w[None],wide=True)[0],dtype=np.int64,order='C')
        assert reference.shape==(count,V)
        lib.exact(count,*mem(reference,ids[a],z[a],ns[a],lim[a]))
    del reference
    records=[]
    for k,step in enumerate(scales):
        U=i32((y+step//2)//step)
        usq=(U.astype(np.int64)**2).sum(1)
        rem=y-U.astype(np.int64)*step
        er=(rem**2).sum(1)
        e=i32([(math.isqrt(int(a)-1)+step)//step if a else 0 for a in er])
        assert np.max(usq)<=1024**2 and e.max()<=16 and (er<=(step*e.astype(np.int64))**2).all()
        assert int(abs(U).max())<1024
        # |dot| and the sum of absolute products are < 2^22, so every
        # addition of these integer products is exact in binary32.
        threshold=i32(T//step)
        Q=mx.array(U).astype(mx.float32)
        for lo in range(0,n,96):
            a=slice(lo,lo+96)
            products=i32(np.array(Q[a]@W))
            count=len(products)
            assert products.shape==(len(U[a]),V)
            # Cross-check two complete vocabulary rows per target.
            for ix in (ids[a,0],(np.arange(count)*6751+lo)%V):
                assert np.array_equal(products[np.arange(count),ix],
                    np.einsum('ij,ij->i',U[a],wi[ix],dtype=np.int64))
            lib.census(count,*mem(products,R,e[a],ids[a],ns[a],threshold[a],known,tapped[k],result[k,a]))
        for b,arm in enumerate(arms):
            edges=np.flatnonzero(tapped[k,b])
            tiles=len(np.unique(edges//1024))
            price,block=min((1024*(d*len(np.unique(edges//d))+2048//d*tiles),d) for d in [2**r for r in range(11)])
            rec=dict(item=item,rule=arm,scale=step,targets=n,leaders=int(ns[:,b].sum()),pairs=n*V,
                ids=len(edges),tiles=tiles,B=block,terms=price,max_norm2=int(usq.max()),peak=int(abs(U).max()),error=int(e.max()))
            rec.update(zip(names,map(int,result[k,:,b].sum(0))))
            records.append(rec)
    return records,result
rows=[]
best=[]
for i,((item,p,s),ref) in enumerate(zip(json.loads(panel),read('connected-claim/items.csv'),strict=True)):
    path=work/f'{i}.npz'
    if path.exists():
        x=np.load(path)
        assert str(x['stamp'])==stamp
        group,result=json.loads(str(x['rows'])),x['result']
    else:
        group,result=run(i,item,p,s,ref)
        np.savez(path,stamp=stamp,rows=json.dumps(group),result=result)
    rows.extend(group)
    for b,arm in enumerate(arms):
        r=result[:,:,b]
        assert np.all(r[:,:,15]==V-r[:,:,14]+2*r[:,:,12])
        for method,cost in [('listed',r[:,:,1]+r[:,:,2]),('dyadic',r[:,:,15]+2*r[:,:,3]),
                            ('charge',r[:,:,15]+2*r[:,:,3]+1024*r[:,:,3]+4*(r[:,:,1]+r[:,:,5]))]:
            j=cost.argmin(axis=0)
            totals=r[j,np.arange(len(j))].sum(0)
            rec=dict(item=item,rule=arm,choice=method,leaders=group[b]['leaders'],targets=len(s),pairs=V*len(s))
            rec.update(zip(names,map(int,totals)))
            rec.update({f'count_{k}':int((j==k).sum()) for k in range(len(scales))})
            best.append(rec)
    if i%2==1:
        print('done',i+1,group[10]['extra'],group[10]['tests'],flush=True)
        gc.collect()
        mx.clear_cache()
reg.save(out,'items',rows)
reg.save(out,'choices',best)
def aggregate(values,field):
    ans=[]
    for arm in arms:
        for code in dict.fromkeys(r[field] for r in values):
            a=[r for r in values if (r['rule'],r[field])==(arm,code)]
            assert len(a)==64
            t=dict(rule=arm,**{field:code})
            for name in a[0]:
                if name in ('item','rule',field,'B'):continue
                fn=max if name in ('max_norm2','peak','error') else sum
                t[name]=fn(r[name] for r in a)
            assert t['pairs']==2639888000
            ans.append(t)
    return ans
reg.save(out,'summary',aggregate(rows,'scale'))
reg.save(out,'oracle',aggregate(best,'choice'))
reg.save(out,'weights',[dict(embedding=sha(wi),gamma=sha(gamma),radius=sha(R),lo=int(R.min()),hi=int(R.max()),min_w=int(wi.min()),max_w=int(wi.max()))])
