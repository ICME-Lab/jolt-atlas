"""I0652. Static weight inventory and dynamic signed GEMM guards."""
import csv,ctypes as ct,sys
import numpy as np
import integer as d
import trajectory as tr
from single import out,bf,bits,save
from trajectory import n,model,work,home,names,sha,read,maxmag
assert sys.argv[5:] in (['row'],['head'])
arm=d.arm
prefix='' if arm=='row' else arm
library=ct.CDLL(str(home/'census.dylib'))
library.census.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
library.census.restype=ct.c_int
def baseline(tag):
    with (out/f'{arm}{tag}4.csv').open() as f:return list(csv.DictReader(f))
reports={(r['history'],int(r['depth'])):r for r in baseline('layers')}
registrations=baseline('bounds')
tiles=[];products=[];upper=[]
def inspect(layer,part,w,start=0):
    y=np.ascontiguousarray(w,dtype=float)
    rows,m=y.shape
    a,b=(rows+511)//512,m//512
    assert start%512==0 and m==b*512
    h=np.zeros((a,b,18),dtype='<i8')
    assert library.census(y.ctypes.data,rows,m,h.ctypes.data)==0
    assert (h.sum(2)==512**2).all()
    for k in (8,12,16):
        q=1<<(k-1)
        assert h[:,:,k+1:].sum()==np.count_nonzero((w< -q)|(w>=q))
    for i in range(a):
        for j in range(b):
            r=dict(layer=layer,matrix=part,row=start//512+i,col=j)
            r.update(('b'+str(t),v) for t,v in enumerate(h[i,j]) if t)
            tiles.append(r)
def guard(i,j,y,w,result):
    mag=maxmag(w)
    assert len(y)==1024 and y.shape[1]==w.shape[1]==9728
    assert maxmag(y)*9728<2**63
    a=abs(y).sum(1)
    assert int(a.max())*mag<2**63
    b=a*mag
    limit=1<<53
    sel=np.flatnonzero(b>=limit)
    r=dict(layer=i,history=names[j],input=maxmag(y),out=maxmag(result),
           simple=int(b.max()),uncertain=len(sel))
    for width in (2560,512,128):
        r['absolute'+str(width)]=r['signed'+str(width)]=0
        r['fail_abs'+str(width)]=r['fail_signed'+str(width)]=0
    if len(sel):
        x=y[sel]
        wp=w.astype('<i8')
        u=np.maximum(x,0);v=np.maximum(-x,0)
        for width in (2560,512,128):
            z=wp.reshape(-1,width,9728)
            p=np.maximum(z.max(1),0);q=np.maximum(-z.min(1),0)
            absolute=abs(x)@np.maximum(p,q).T
            signed=np.maximum(u@p.T+v@q.T,u@q.T+v@p.T)
            assert (signed<=absolute).all() and (absolute<=b[sel,None]).all()
            assert (abs(result[sel]).reshape(len(sel),-1,width).max(2)<=signed).all()
            for key,c in [('abs',absolute),('signed',signed)]:
                peak=c.max(1)
                r[('absolute' if key=='abs' else key)+str(width)]=peak.max()
                r['fail_'+key+str(width)]=(peak>=limit).sum()
    products.append(r)
def normalize(x,k,s,j):
    h,t=tr.direction(x,k,40)
    assert not t[:,6].any()
    for exp in (18,20,22):
        idx=np.flatnonzero(t[:,1]>1<<exp)
        if not len(idx):continue
        d,m=t[idx,:2].T
        c=(d-65536)//(m-1)
        assert c.min()>=1 and c.max()<=65536
        r=x[idx]-d[:,None]*h[idx]+(d[:,None]>>1)
        u=np.minimum(r//c[:,None],m[:,None]-1)
        assert r.min()>=0 and (r<d[:,None]).all()
        high=u>>exp
        assert (high<(m[:,None]>>exp)).all()
        if arm=='head' and exp==20:
            # I0654. Always use the full 20-bit upper interval on a wide band.
            a=m>>20
            assert a.min()>=2 and a.max()<=16
            value=u//a[:,None]
            l=r-(a*c)[:,None]*value
            width=(65536+(a-1)*c)[:,None]
            assert value.min()>=0 and value.max()<1<<20
            assert l.min()>=0 and (l<width).all() and (l+(1<<20)-width<(1<<20)).all()
            assert np.array_equal((value%65536)+65536*(value>>16),value)
            assert np.array_equal(r,l+(a*c)[:,None]*value)
        for pos,b,row in zip(idx,m,high,strict=True):
            upper.append(dict(history=names[j],stage=s,exponent=exp,position=pos,
                 bits=int(b).bit_length()-1-exp,nonzero=np.count_nonzero(row),peak=row.max()))
    return h
start=0
for r in read('cover-ranges'):
    if r['model']!=model:continue
    raw=(work/'ffn/embedding'/f"{model}-{r['offset']}-{r['stop']}.bf16").read_bytes()
    assert int(r['first'])==start and sha(raw)==r['sha256']
    a=bits(bf(raw,(int(r['rows']),n)),12)
    inspect(-1,'embed',a,start);start+=len(a)
assert start==151936
states=tr.integer(tr.X*4096)<<28
del tr.X
mask=np.zeros(1<<21,dtype='<u8')
for i in range(36):
    weights,gain,lim,powers=d.compile_layer(i)
    assert {k:str(v) for k,v in lim.items()}==registrations[i]
    for part,w in zip(('q','k','v','o','gate','up','down'),weights,strict=True):inspect(i,part,w)
    tr.magnitudes={id(w):maxmag(w) for w in weights}
    G,U,D=weights[-3:]
    for j,name in enumerate(names):
        x=states[j]
        h=normalize(x,1024,2*i,j)
        att,report=d.attention(h,weights,gain,lim,i,j,mask,powers)
        mid=x+att
        h=normalize(mid,256,2*i+1,j)
        f=tr.label(tr.project(h,G))[1]
        y=tr.project(h,U)*f
        change,split=tr.down(y,D)
        guard(i,j,y,D,change)
        x[:]=mid+change
        assert sha(x)==reports[name,i+1]['state_sha256'] and maxmag(x)<2**57
        del change,att,y,f,mid,h
    del weights,G,U,D,w
    print(i+1,len(tiles),sum(r['uncertain'] for r in products),sum(r['fail_abs2560'] for r in products),
          sum(r['fail_signed128'] for r in products),flush=True)
for j,x in enumerate(states):normalize(x,1024,72,j)
assert len(tiles)==15345 and len(products)==288
save(prefix+'widths4',tiles);save(prefix+'guards4',products);save(prefix+'upper4',upper)
