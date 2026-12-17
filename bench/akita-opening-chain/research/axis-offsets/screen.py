"""I0577. Minimum lossless signed width for two integer offsets on the fixed tiles."""
from pathlib import Path
import csv,hashlib,sys
import numpy as np
work,out=map(Path,sys.argv[1:])
if not __debug__:raise RuntimeError('enable assertions')
def read(f):
    with (out.parent/f).open() as g:return list(csv.DictReader(g))
def write(f,rows):
    with (out/(f+'.csv')).open('w') as g:
        w=csv.DictWriter(g,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def sha(a):return hashlib.sha256(a).hexdigest()
def ring(pred,changed):
    # Each predecessor has a directed edge to the slot. Read the cycle in forward order.
    done=set()
    for y in changed:
        x=int(y)
        seq=[]
        pos={}
        while x>=0 and x not in done:
            pos[x]=len(seq)
            seq.append(x)
            done.add(x)
            x=pred[x]
        if x in pos:
            walk=seq[pos[x]:][::-1]
            if walk[0]>=n:walk=walk[1:]+walk[:1]
            assert len(walk)%2==0 and len(walk)>=4
            return walk
def solve(w,b):
    m=1<<(b-1)
    a=np.zeros(n,'<i4')
    t=a.copy()
    pred=[-1]*(2*n)
    for step in range(2*n+2):
        # A complete pass over each orientation or just the decreased sources.
        rid=np.arange(n) if step==0 else rid
        z=a[rid,None]+(m-1)-w[rid]
        p=z.argmin(axis=0)
        low=z[p,col]
        cid=np.flatnonzero(low<t)
        if len(cid):
            t[cid]=low[cid]
            for j,i in zip(cid,rid[p[cid]],strict=True):pred[n+int(j)]=int(i)
        use=col if step==0 else cid
        if not len(use):return (a,t),None
        z=t[use,None]+m+w.T[use]
        p=z.argmin(axis=0)
        low=z[p,col]
        rid=np.flatnonzero(low<a)
        if not len(rid):return (a,t),None
        a[rid]=low[rid]
        for i,j in zip(rid,use[p[rid]],strict=True):pred[int(i)]=int(j)+n
        cyc=ring(pred,rid)
        if cyc is not None:
            ix=np.array(cyc[::2])
            iy=np.array(cyc[1::2])-n
            assert min(ix)>=0 and max(ix)<n and min(iy)>=0 and max(iy)<n
            total=int((w[ix,iy]-w[np.roll(ix,-1),iy]).sum())
            limit=len(ix)*(2*m-1)
            assert total>limit
            return None,(ix,iy,total,limit)
    raise AssertionError('no certificate')
def smallest(a):return max(1,int(a).bit_length())
def center(lo,hi,m):
    # The minimum magnitude shift giving [-m,m-1] when a single axis works.
    return np.where(hi>=m,hi-m+1,np.minimum(lo+m,0))
def count(x,m):return int(np.count_nonzero((x< -m)|(x>=m)))
def sparse(a,t,w,m):
    # Remove redundant offsets, preserving every entry's interval.
    for _ in range(2):
        a=center((w+t).min(axis=1),(w+t).max(axis=1),m)
        z=w-a[:,None]
        t=-center(z.min(axis=0),z.max(axis=0),m)
    val,n0=np.unique(np.r_[a,t],return_counts=True)
    v=int(val[n0.argmax()])
    return a-v,t-v
def blocks():
    meta=read('deferred-updates/model.csv')[0]
    head=np.memmap(work.parent/'vocabulary-proof/private/W','<i2','r',shape=(151936,n))
    tail=np.memmap(work.parent/'deferred-updates/weights','<i2','r',shape=(224,n,n))
    assert sha(head)==meta['vocabulary'] and sha(tail)==meta['tail']
    for i in range(149):
        a=np.zeros((n,n),'<i2')
        x=head[i*n:(i+1)*n]
        a[:len(x)]=x
        yield i,'embedding',a
    for j,r in enumerate(read('deferred-updates/tiles.csv')):
        assert j+149==int(r['index']) and sha(tail[j])==r['weight_sha256']
        yield j+149,r['op'],tail[j]
n=1024
col=np.arange(n)
table,paths,offsets=[],[],[]
for i,op,W in blocks():
    w=W.astype('<i4')
    x,y=int(w.min()),int(w.max())
    raw=max(-x-1,y).bit_length()+1
    one=smallest(y-x)
    row=smallest(np.ptp(w,axis=1).max())
    column=smallest(np.ptp(w,axis=0).max())
    width=min(row,column)
    assert 1<width<=one<=raw
    a=np.zeros(n,'<i4');t=a.copy()
    m=1<<(width-1)
    if row<=column:a=center(w.min(axis=1),w.max(axis=1),m)
    else:t=-center(w.min(axis=0),w.max(axis=0),m)
    while True:
        assert width>1
        result,cert=solve(w,width-1)
        if cert is not None:break
        a,t=result
        width-=1
        m>>=1
    ix,iy,total,limit=cert
    paths.append(dict(tile=i,rejected=width-1,rows=' '.join(map(str,ix)),cols=' '.join(map(str,iy)),contrast=total,limit=limit))
    for j in range(2):
        v=w-a[:,None]+t
        assert not count(v,m) and np.array_equal(v+a[:,None]-t,w)
        if not j:a,t=sparse(a,t,w,m)
    assert np.max(abs(a))<32768 and np.max(abs(t))<32768
    for side,k in [('a',a),('t',t)]:
        if k.any():
            offsets.append(dict(tile=i,side=side,indices=' '.join(map(str,np.flatnonzero(k))),values=' '.join(map(str,k[k!=0]))))
    data=dict(tile=i,role=op,lo=x,hi=y,raw=raw,constant=one,row=row,column=column,both=width,terms=len(ix),
              nonzero_a=int(np.count_nonzero(a)),nonzero_t=int(np.count_nonzero(t)),max_shift=int(max(abs(a).max(),abs(t).max())),
              exceptions=count(w,m),short_min=v.min(),short_max=v.max(),short_sha256=sha(v.astype('<i2')))
    table.append(data)
    if i%64==63:print(i+1,flush=True)
assert len(table)==len(paths)==373
write('tiles',table)
write('paths',paths)
write('offsets',offsets)
# Separate replay from serialized witnesses, independent of optimization.
A=np.zeros((373,2,n),'<i4')
for r in read(out.resolve()/'offsets.csv'):
    vi,vc=[list(map(int,r[key].split())) for key in ('indices','values')]
    assert len(vi)==len(vc)==len(set(vi))
    A[int(r['tile']),['a','t'].index(r['side']),vi]=vc
for (i,op,W),r,path in zip(blocks(),read(out.resolve()/'tiles.csv'),read(out.resolve()/'paths.csv'),strict=True):
    assert i==int(r['tile'])==int(path['tile']) and op==r['role']
    a,t=A[i];b=int(r['both']);u=1<<(b-1)
    v=W-a[:,None]+t
    assert v.min()>=-u and v.max()<u and sha(v.astype('<i2'))==r['short_sha256']
    assert np.array_equal(W,v.astype('<i2')+a[:,None]-t)
    p,q=[list(map(int,path[key].split())) for key in ('rows','cols')]
    assert len(p)==len(q)==int(r['terms']) and int(path['rejected'])==b-1
    s=sum(int(W[k,j])-int(W[h,j]) for k,j,h in zip(p,q,p[1:]+p[:1],strict=True))
    assert s==int(path['contrast']) and s>int(path['limit'])==len(p)*(u-1)
rows=[]
for op in dict.fromkeys(x['role'] for x in table):
    g=[x for x in table if x['role']==op]
    for key in ['raw','constant','row','column','both']:
        vals=[x[key] for x in g]
        rows.append(dict(role=op,kind=key,tiles=len(g),smallest=min(vals),widest=max(vals),
                        total_bits=sum(vals)*n*n,**{'b'+str(j):vals.count(j) for j in range(1,14)}))
        print(op,key,sorted({i:vals.count(i) for i in vals}.items()))
    print('offsets',sum(x['nonzero_a']+x['nonzero_t'] for x in g),'exceptions',sum(x['exceptions'] for x in g),
          'long cycles',sum(x['terms']>2 for x in g))
write('summary',rows)
