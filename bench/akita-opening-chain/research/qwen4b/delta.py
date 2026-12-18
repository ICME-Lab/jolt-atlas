"""I0649 and I0651. Propagate the bounded write and read through 18 recurrent blocks."""
import ctypes as ct,csv,math,sys
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import trajectory as tr
from trajectory import direction,integer,sha,save,work,home,cache,model,n,names,ids,out,maxmag
assert tr.tag=='08'
stamp=sys.argv[5] if len(sys.argv)>5 else 'delta'
assert stamp in ('delta','drive')
arms={'pow5':('binary',5),'int5':('integer',5),'int9':('integer',9)}
if stamp=='drive':
    arms={'common':('common',5),'held':('integer',5),'key':('integer',5),
          'g16':('unit',5),'g2':('unit',5),'word':('unit',5),'q896':('unit',5)}
def rows(path):return list(csv.DictReader(path.open()))
plan={}
for r in rows(out/'delta-plan.csv'):
    if r['goal']!='proxy' or r['arm'] not in ('binary','integer','common'):continue
    f=np.fromstring(r['factors'],sep=' ',dtype='<i8');G=int(r['G'])
    assert f.shape==(128,) and min(f)>=1 and f@f<=417 and 1<=G<=2048 and (64*G%f==0).all()
    plan[int(r['layer']),int(r['head']),r['arm']]=G,f
assert len(plan)==864
def line(r):return tuple(int(r[k]) for k in ('h','a','p'))
grid=[line(r) for r in rows(out.parent/'prime-clock/policy.csv') if r['arm']=='wide_joint']
for r in rows(out.parent/'raised-clock/retuned.csv'):grid[int(r['j'])]=line(r)
policy=np.array(grid,dtype='<i8')
assert policy.shape==(257,3) and (policy[:,1]==1).all()
assert (512*policy[:,0]**2<=policy[:,2]).all() and policy[:,2].min()>=26213917
lib=ct.CDLL(str(home/'pairs.dylib'))
P=ct.c_void_p
lib.set_window.argtypes=[ct.c_int];lib.set_window.restype=None
lib.pairs.argtypes=[ct.c_int64,ct.c_int,ct.c_int64]+[P]*11
lib.pairs.restype=None
query=ct.CDLL(str(home/'dir.dylib')).direct
query.argtypes=[ct.c_int]+[P]*4;query.restype=ct.c_int
zero=np.zeros(1024,dtype='<i8')
def sphere(x,R):
    d=x/np.sqrt(np.sum(x*x,axis=1,keepdims=True)+1e-6)
    target=abs(d)*R[:,None]
    y=integer(target)
    while True:
        j=np.flatnonzero(np.sum(y*y,1)>R*R)
        if j.size==0:break
        u=y[j]
        loss=1-2*(u-target[j])
        ix=np.argmin(np.where(u>0,loss/np.maximum(1,2*u-1),2.),axis=1)
        y[j,ix]-=1
    return np.ascontiguousarray(y*np.sign(d).astype('<i8'))
def core(op,x,layer,j,arm):
    kind,W=arms[arm]
    S=1<<((9-W)//2)
    R=896 if arm=='q896' else 512
    gain=1 if arm in ('word','q896') else 2 if arm=='g2' else 16
    lo,hi={1:(-1024,64511),2:(-32768,32767),16:(-4096,4096)}[gain]
    a=op.in_proj_a(x)[0];b=op.in_proj_b(x)[0];z=op.in_proj_z(x)
    qkv=op.in_proj_qkv(x)
    u=nn.silu(op.conv1d(mx.pad(qkv,((0,0),(3,0),(0,0)))))
    mx.eval(a,b,z,u)
    q,k,v=np.asarray(u).reshape(1024,3,16,128).astype(float).transpose(1,2,0,3)
    beta=np.exp(-np.logaddexp(0.,-np.asarray(b).astype(float)))
    negative=np.exp(np.asarray(op.A_log).astype(float))*np.logaddexp(0.,np.asarray(a).astype(float)+np.asarray(op.dt_bias))
    ticks=integer(negative*(2.**32/math.log(2)))
    assert ticks.min()>=0 and int(ticks.max())*1024<2**63
    t=np.cumsum(ticks,axis=0)
    m=257*np.exp2((((t>>16)&65535)+.5)/65536)
    up=2*m>=1025
    exponents=(t>>32)+up
    clocks=np.where(up,257,np.minimum(511,integer(m)))
    gates=integer(256*beta)
    assert 0<=gates.min()<=gates.max()<=256 and 257<=clocks.min()<=clocks.max()<=511
    result=np.empty((1024,16,128),dtype='<i8')
    lib.set_window(W)
    for i in range(16):
        G,f=(3,np.ones(128,dtype='<i8')) if kind=='unit' else plan[layer,i,kind]
        scale=1024*G//(gain*f)
        assert (gain*f*scale==1024*G).all()
        e,s,g=[np.ascontiguousarray(x[:,i]) for x in (exponents,clocks,gates)]
        assert (np.diff(e)>=0).all() and (s[1:]<<np.minimum(np.diff(e),1)>=s[:-1]).all()
        h,alpha,D=np.ascontiguousarray(policy[g].T)
        K=S*sphere(k[i],h) if arm=='held' else sphere(k[i],S*h)
        Q=S*sphere(q[i],np.full(1024,R)) if arm in ('held','key') else sphere(q[i],np.full(1024,R*S))
        assert (np.sum(K*K,axis=1)<=(S*h)**2).all() and (np.sum(Q*Q,axis=1)<=(R*S)**2).all()
        raw=integer(v[i]*scale)
        val=np.ascontiguousarray(raw.clip(lo,hi))
        assert maxmag(val)*gain<=65536
        buf=np.empty((4,1024,128),dtype='<i8')
        inputs=(e,s,g,zero,val,K,Q,h,D,alpha,buf)
        assert all(x.flags.c_contiguous and x.dtype==np.int64 for x in inputs)
        lib.pairs(8380861,0,gain,*[x.ctypes.data for x in inputs])
        write,_,pre,post=buf
        assert maxmag(pre)<=316000000000000 and maxmag(write)<=16775167
        assert np.array_equal((pre+(D[:,None]>>1))//D[:,None],write)
        assert maxmag(post)<2**54
        row=post*f
        physical=128*1024*G*512*R*s
        assert maxmag(row)<2**57 and physical.min()>0
        H=np.empty_like(row);checks=np.empty((1024,8),dtype='<i8')
        rc=query(1024,*[v.ctypes.data for v in (physical,row,H,checks)])
        assert rc==0 and checks[:,0].min()>65536 and checks[:,0].max()<=2**39
        dense=post.astype(float)/(512*s[:,None]*R*gain*scale)
        assert np.array_equal(dense,row/((512*s[:,None]*R*1024*G).astype(float)))
        ref=dense/np.sqrt(np.mean(dense*dense,axis=1,keepdims=True)+128e-6)
        err=H/2048-ref
        assert np.max(np.mean(err*err,axis=1))<=(1/4096+1/16384+1e-14)**2
        result[:,i]=H
        width=np.arange(1,1025)-np.searchsorted(e,e-W)
        items.append(dict(arm=arm,layer=layer,head=i,history=names[j],G=G,window=W,
            peak=abs(v[i]).max(),code=maxmag(raw),clips=(raw!=val).sum(),sse=np.sum((val/scale-v[i])**2),
            e=e[-1],live=width.sum(),full=(width==np.arange(1,1025)).sum(),expired=(width==1).sum(),
            update=maxmag(write),drive=maxmag(pre),post=maxmag(post),column=maxmag(row),max_d=checks[:,0].max(),
            wide=(checks[:,0]>2**32).sum(),jumps=checks[:,5].sum(),direction=maxmag(H),digest=sha(H)))
        if stamp=='drive':
            items[-1].update(gain=gain,R=R,low=(raw<lo).sum(),min_code=raw.min(),max_code=raw.max(),
                round_sse=np.sum((raw/scale-v[i])**2),clip_sse=np.sum(((val-raw)/scale)**2))
    y=mx.array(result.astype('f4')/2048)*op.norm.weight
    return op.out_proj((y.reshape(1,1024,-1)*nn.silu(z)))[0]
items=[];traces=[];addresses=[]
init=integer(tr.X*4096)<<28
states={arm:init.copy() for arm in arms}
del init,tr.X
for depth in range(24):
    block,weights=tr.block(depth)
    G,U,D=weights[:3]
    tr.magnitudes={id(w):maxmag(w) for w in weights}
    for arm in arms:
        for j,name in enumerate(names):
            x=states[arm][j]
            inp=block.input_layernorm(mx.array(np.ldexp(x.astype('f4'),-40)[None]))
            if block.is_linear:change=core(block.linear_attn,inp,depth,j,arm)
            else:change=block.self_attn(inp,'causal',None)[0]
            update=integer(np.asarray(change)*2.**34)<<6
            assert maxmag(x)+maxmag(update)<2**57
            mid=x+update
            h,aux=direction(mid,256,40)
            g=tr.project(h,G)
            f=tr.label(g)[1]
            ff,_=tr.down(tr.project(h,U)*f,D)
            assert maxmag(ff)<=tr.bound(depth,'single') and maxmag(ff)+maxmag(mid)<2**57
            x[:]=mid+ff
            traces.append(dict(history=name,layer=depth,arm=arm,recurrent=int(block.is_linear),
                inc=maxmag(update),ffn=maxmag(ff),gate=maxmag(g),max_d=aux[:,0].max(),state=maxmag(x),state_sha256=sha(x)))
    del block,G,U,D,weights
    if depth%4==3:save(stamp+'-heads',items);save(stamp+'-layers',traces)
    print(depth+1,len(items),sum(int(x['clips']) for x in items),flush=True)
assert len(items)==len(arms)*8*288
for j,name in enumerate(names):
    prev=np.load(cache/(name+'.npz'))['raw'][0]
    bundle=dict(ids=ids[j],ref=prev)
    for arm in arms:
        z=states[arm][j];h,aux=direction(z,1024,40)
        bundle[arm]=h.astype('<i4')
        addresses.append(dict(model=model,history=name,arm=arm,state_sha256=sha(z),h_sha256=sha(bundle[arm]),
            error=tr.magnitude(z*2.**-40-prev),energy=tr.magnitude(prev)))
    np.savez(home/f'{stamp}end08-{name}.npz',**bundle)
save(stamp+'addresses08',addresses)
