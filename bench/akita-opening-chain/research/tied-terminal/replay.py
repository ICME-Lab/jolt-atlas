"""I0570. Export the final state and a separate sum of actual output products."""
import gc, hashlib, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'short-prefix'))
import generate as g
from generate import mx, sha, read, work, out, write

if not __debug__: raise RuntimeError('enable assertions')
base=work.parent/'vocabulary-proof'
dest=work.parent/'tied-terminal'/'public'
dest.mkdir(parents=True,exist_ok=True)
model=g.build()
rope=model.rope_tables
mat,direction=g.mat,g.direction
def product(x,w):
    u=mat(x,w)
    terms.append(u)
    return u
def record(x,b):
    h,m=direction(x,b)
    final[:]=[x,h,m[:,0]]
    return h,m
g.mat,g.direction=product,record
rows=[]
for (item,p,s),orig,ref in zip(g.fixed,read('short-prefix/fixed.csv'),read('vocabulary-proof/sources.csv'),strict=True):
    seq=(p+s)[:-1]
    assert int(orig['item'])==int(ref['item'])==item and s[-1] in g.g.stops
    terms,final=[],[]
    sig=hashlib.sha256()
    y,e,a=g.forward(model,mx.array([seq]),[g.BatchKVCache([0]) for _ in range(28)],
                    0,mx.array([0]),rope,len(s),sig)
    mx.eval(y,e,a,*final,*terms)
    assert sig.hexdigest()==orig['digest'] and int(e[5])==0 and int(mx.max(a))==int(orig['gap'])
    assert len(terms)==84
    x,h,d=[np.asarray(z) for z in final]
    assert x.shape==h.shape==(len(seq),1024) and d.shape==(len(seq),)
    total=np.zeros_like(x,dtype='<i8')
    peak=0
    # Reverse order, checking bounds before each addition.
    for u in reversed(terms):
        t=np.asarray(u)
        assert t.dtype==np.int64 and -(1<<61)<t.min() and t.max()<1<<61
        total+=t
        assert -(1<<61)<total.min() and total.max()<1<<61
        peak=max(peak,int(abs(total).max()))
    assert np.array_equal(x-total,np.array(model.emb[mx.array(seq)],'<i8')<<24)
    old=(base/'public'/str(item)).read_bytes()
    head=np.asarray([item,len(p),len(s),*p,*s],'<u4').tobytes()
    assert sha(old)==ref['source_sha256'] and old==head+h[-len(s):].astype('<i4').tobytes()
    data=head+d.astype('<i8').tobytes()+x.astype('<i8').tobytes()+total.tobytes()
    (dest/str(item)).write_bytes(data)
    rows.append(dict(item=item,inputs=len(seq),targets=len(s),public_bytes=len(data),
                     partial_peak=peak,final_peak=int(abs(x).max()),d_min=int(d.min()),d_max=int(d.max()),
                     source_sha256=sha(data),h_sha256=sha(h.astype('<i4')),trace_sha256=sig.hexdigest()))
    if len(rows)%4==0:
        print(len(rows),item,flush=True)
        mx.clear_cache()
        gc.collect()
write(out/'sources.csv',rows)
