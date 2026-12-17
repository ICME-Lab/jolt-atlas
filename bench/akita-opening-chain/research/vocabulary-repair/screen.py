"""I0564. Fixed-width alternatives and row oracles on the same signed queries."""
import csv,ctypes as ct,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import mlx.core as mx
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'research/folded-prefix'))
import registered as reg
root,data,work,out=map(Path,sys.argv[1:])
def read(k):return list(csv.DictReader((out.parent/k).open()))
def sha(v):return hashlib.sha256(v).hexdigest()
def i32(x):return np.ascontiguousarray(x,dtype='<i4')
def mem(*v):
    assert all(t.flags.c_contiguous for t in v)
    return [t.ctypes.data for t in v]
panel=(data.parent/'answer-proof/fixed.json').read_bytes()
assert sha(panel)=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
raw=reg.read(root)
V=151936
W=raw('model.embed_tokens')
wi=np.empty((V,1024),'<i2')
for j in range(0,V,2048):wi[j:j+2048]=reg.grid(W[j:j+2048],10)
del W
gamma=reg.grid(raw('model.norm'),10)
R=i32([math.isqrt(int(a)-1)+1 if a else 0 for a in np.einsum('ij,ij->i',wi,wi,dtype=np.int64)])
meta=read('vocabulary-blocks/weights.csv')[0]
assert [sha(a) for a in (wi,gamma,R)]==[meta[k] for k in ('embedding','gamma','radius')]
assert int(R.max())<=2048
mx.set_cache_limit(352<<20)
W=mx.array(wi.astype(np.int32)).astype(mx.float32).T
mx.eval(W)
lib=ct.CDLL(str(work/'repair.dylib'))
lib.repair.argtypes=[ct.c_int]+[ct.c_void_p]*5
lib.repair.restype=None
scale=1<<19
obs=[a for a in read('vocabulary-blocks/items.csv') if a['rule']=='cap' and int(a['scale'])==scale]
N=[8,16,32,64,128]
arms=['exact','offset','affine']
names='blocks fail negative high_alone bias_blocks linear wide slopes wide_high changes largest single improved worsened'.split()
def run(i,item,p,s,ref,baseline):
    a=np.load(data/f'row-{i}.npz')
    y=a['h'].astype(np.int64)*gamma
    ids,z,pol=a['ids'],a['z'],a['policy']
    assert item==int(ref['item'])==int(baseline['item'])
    assert sha(np.stack([ids,z],axis=2).astype('<i4'))==ref['leaders_sha256']
    assert sha(pol)==ref['certificate_sha256']
    last=np.take_along_axis(z,pol[:,5:6]-1,axis=1)[:,0]
    bound=i32(2*np.minimum(last-1,pol[:,6]))
    assert bound.min()>0 and bound.max()<=1<<21
    q=i32((y+scale//2)//scale)
    assert (q.astype(np.int64)**2).sum(1).max()==int(baseline['max_norm2'])<=1024**2
    rem=(y-q.astype(np.int64)*scale)**2
    e=i32([(math.isqrt(int(t)-1)+scale)//scale if t else 0 for t in rem.sum(1)])
    assert e.max()==int(baseline['error'])<=16
    Q=mx.array(q).astype(mx.float32)
    n=len(s)
    result=np.zeros((n,5,3,len(names)),np.int64)
    for lo in range(0,n,72):
        sl=slice(lo,lo+72)
        dot=i32(np.array(Q[sl]@W))
        ix=ids[sl,0]
        assert np.array_equal(dot[np.arange(len(ix)),ix],np.einsum('ij,ij->i',wi[ix],q[sl],dtype=np.int64))
        lib.repair(len(ix),*mem(dot,R,e[sl],bound[sl],result[sl]))
    assert (result[:,:,:,2].sum(axis=0)==int(baseline['negative'])).all()
    assert (result[:,:,:,9]>=result[:,:,0:1,9]).all()
    return result
def columns(r,k,arm):
    a={name:r[:,j] for j,name in enumerate(names)}
    assert (a['wide']==a['wide_high']+a['linear']).all()
    assert (a['negative']<=a['linear']).all()
    a['words']=2*a['blocks']
    a['bits']=a['blocks']+(k+4)*a['changes']+25*a['wide']
    if arm:a['bits']+=a['changes']+(a['changes']-a['wide'])*(5 if arm==1 else 9)
    return np.column_stack(list(a.values()))
cols=names+['words','bits']
def reduce(t):
    return {name:int((max if name=='largest' else sum)(t[:,i])) for i,name in enumerate(cols)}
allrows=[]
choices=[]
stamp=sha(Path(__file__).read_bytes()+Path(__file__).with_name('repair.cpp').read_bytes()+panel)
for i,((item,p,s),ref,baseline) in enumerate(zip(json.loads(panel),read('connected-claim/items.csv'),obs,strict=True)):
    cache=work/f'pair{i}.npz'
    if cache.exists():
        a=np.load(cache)
        assert str(a['stamp'])==stamp
        result=a['result']
    else:
        result=run(i,item,p,s,ref,baseline)
        np.savez(cache,stamp=stamp,result=result)
    for b,arm in enumerate(arms):
        v=[]
        for k,n in enumerate(N):
            a=columns(result[:,k,b],k,b)
            v.append(a)
            assert (a[:,0]==V//n).all()
            # The mean above 65535 moves into a default offset.
            assert int(sum(a[:,1]+a[:,12]-a[:,13]))==len(s)*(V//n)-int(baseline[f'pass{n}'])
            allrows.append(dict(item=item,method=arm,width=n,targets=len(s),**reduce(a)))
        M=np.stack(v)
        for price in [1,4,16,64,256]:
            j=(M[:,:,-1]+price*M[:,:,-2]).argmin(axis=0)
            best=reduce(M[j,np.arange(len(s))])
            best['bits']+=3*len(s)
            choices.append(dict(item=item,method=arm,word_price=price,targets=len(s),**best,
                **{f'n{n}':int((j==k).sum()) for k,n in enumerate(N)}))
    if i%2==1:print('done',i+1,allrows[-4]['changes'],allrows[-4]['bits'],flush=True)
def total(rows,which):
    totals=[]
    for b in arms:
        for value in dict.fromkeys(r[which] for r in rows):
            t=[r for r in rows if r['method']==b and r[which]==value]
            assert len(set(r['item'] for r in t))==len(t)==64
            a=dict(method=b,**{which:value})
            for k in t[0]:
                if k not in ('item','method',which):a[k]=(max if k=='largest' else sum)(r[k] for r in t)
            assert a['targets']==17375 and a['negative']==75034
            totals.append(a)
    return totals
for name,rows,key in [('fixed',allrows,'width'),('row',choices,'word_price')]:
    reg.save(out,name,rows)
    reg.save(out,name+'-total',total(rows,key))
