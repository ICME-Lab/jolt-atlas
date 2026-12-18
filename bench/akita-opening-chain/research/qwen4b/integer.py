"""I0648. Full 4B integer decoder with g26 attention and fine-pair FFN."""
import ctypes as ct,math,sys
import numpy as np
import trajectory as tr
from trajectory import bits,bf,maxmag,integer,direction,sha,save,home,cache,model,n,names,ids
from single import cauchy,cap,stat
assert tr.tag=='4' and tr.args.rope_theta==5000000
stamp='full'
arm='g26'
mass=4096
p=40
theta=np.arange(1024)[:,None]*tr.args.rope_theta**(-np.arange(0,128,2)/128)
cos,sin=[bits(t,8).astype('<i8') for t in (np.cos(theta),np.sin(theta))]
table=bits(np.exp(-np.arange(131072)/(64*math.sqrt(128)*(26/16)**2)),12)
cut=int((table>0).sum())
assert table[0]==mass and (np.diff(table)<=0).all() and cut<32768
lib=ct.CDLL(str(home/'attention.dylib'))
V=ct.c_void_p;I=ct.c_int
lib.mix.argtypes=[V,V,I,I,I,V,V];lib.mix.restype=I
lib.compress.argtypes=[V]*5;lib.compress.restype=I
bases=['q','k','v']
def packed(v):
    a=np.ldexp(v,16)
    l=a.min(axis=0);h=a.max(axis=0)
    s=np.zeros(n,dtype='u1')
    while True:
        scale=np.ldexp(1.,s)
        bad=(h>=32767.5*scale)|(l< -32768.5*scale)
        if not bad.any():break
        s[bad]+=1
        assert s.max()<=15
    z=bits(v,16-s.astype(int))
    assert stat(z)[-1]==0
    return z.astype('<i8')<<s,s
def compile_layer(i):
    data={k:bf(b,shape) for k,shape,b in tr.src(i,lambda _:True)}
    def w(k):return data['self_attn.'+k+'.weight']
    before=data['input_layernorm.weight'].astype(float)
    after=data['post_attention_layernorm.weight'].astype(float)
    g=bits(data['mlp.gate_proj.weight']*after,10)
    u=bits(data['mlp.up_proj.weight']*after,12)
    d=bits(data['mlp.down_proj.weight'].astype(float),12)
    o=bits(w('o_proj').astype(float),12)
    assert stat(o)[-1]==0
    g0=np.array([w('q_norm'),w('k_norm')],float).reshape(2,2,64)
    r,q=np.linalg.norm(g0,axis=1)
    scale=np.sqrt(q/r)
    gain=bits(g0*26*np.stack((scale,1/scale))[:,None,:],4).astype('<i8')
    assert maxmag(gain)<32768
    lim=dict(model=model,layer=i,arm=arm,gain=maxmag(gain),gain_sha256=sha(gain),phase_sha256=sha(np.stack([cos,sin])),mass_sha256=sha(table))
    rows=[]
    for key in bases:
        z,s=packed(w(key+'_proj')*before)
        b=(cauchy(z,2686977279)+32768)>>16
        lim[key+'_cap']=int(b.max());lim[key+'_shift']=int(s.max())
        lim[key+'_columns']=np.count_nonzero(s)
        lim[key+'_max']=maxmag(z)
        lim[key+'_sha256']=sha(z)
        rows.append(z)
    vb=np.repeat(b.reshape(8,128),4,axis=0).ravel()*mass
    olim=int(max(cap(o,vb)))<<(p-34)
    lim['o_cap']=olim
    assert olim+2**57<2**63
    return [w.astype(float) for w in (*rows,o,g,u,d)],gain,lim
def shaped(y,gain):
    assert maxmag(y)<2**23
    t=32*np.sum(y*y,axis=2)+4295
    r=np.sqrt(t).astype('<i8')
    assert ((r*r<=t)&(t<(r+1)*(r+1))).all()
    d=r*128
    q=np.maximum(1,(d-2)//65535)
    for s in (1,2,4,8,16):q|=q>>s
    b=(d-65536+q-1)//(2*q)
    out=np.where(d<65536,d,65536+(2*b+1)*q)
    assert (out>=d).all() and ((out-d)<2*q).all()
    a=y[:,:,:64]*gain[0];z=y[:,:,64:]*gain[1]
    numerator=np.concatenate([a*cos-z*sin,z*cos+a*sin],axis=-1)
    den=out[:,:,None]
    rot=(numerator+(den>>1))//den
    assert maxmag(rot)<32768
    res=numerator-den*rot
    assert ((-den<=res*2)&(res*2<den)).all()
    return rot,int(d.min()),int(out.max()),int(q.max()),maxmag(numerator)
def verify(scores,v,actual):
    high=int(scores.max())
    def weight(x):
        gap=x-scores
        return np.where(gap<0,mass+1,table[np.clip(gap,0,131071)]).astype('<i8')
    l=high-1;r=high+32768
    while r>l+1:
        t=(l+r)//2
        if weight(t).sum()>mass:l=t
        else:r=t
    w=weight(r)
    assert w.sum()<=mass<weight(l).sum()
    w[-1]+=mass-int(w.sum())
    assert np.array_equal(actual,w@v)
def attention(h,weights,gain,lim,i,j,tail):
    Q,K,V,O=weights[:4]
    y=[(tr.project(h,w)+32768)>>16 for w in (Q,K,V)]
    m=dict(history=names[j],depth=i+1,arm=arm)
    for key,z,w in zip(bases,y,(Q,K,V),strict=True):
        m[key]=maxmag(z)
        m[key+'_wide']=stat(z)[2]
        assert m[key]<=lim[key+'_cap']
        t=(29*i+31*j)%1024
        assert np.array_equal((w[::311].astype('<i8')@h[t]+32768)>>16,z[t,::311])
    q,k,v=[a.reshape(1024,-1,128).transpose(1,0,2) for a in y]
    q,r,s,t,u=shaped(q,gain[0]);k,a,b,c,d=shaped(k,gain[1])
    m.update(rot=max(maxmag(q),maxmag(k)),head_min=min(r,a),den=max(s,b),stride=max(t,c),numerator=max(u,d))
    assert maxmag(q)*maxmag(k)*128<2**53 and mass*maxmag(v)<2**53
    stats=np.zeros(12,dtype='<i8')
    av=np.empty((1024,32,128),dtype='<i8')
    for k0 in range(8):
        query=q[4*k0:4*k0+4]
        score=query.reshape(-1,128).astype(float)@k[k0].astype(float).T
        assert score.flags.c_contiguous
        rc=lib.mix(score.ctypes.data,table.ctypes.data,cut,32768,mass,stats.ctypes.data,tail.ctypes.data)
        assert rc==0,(rc,i,j,k0)
        assert (score.sum(axis=-1)==mass).all()
        raw=(score@v[k0].astype(float)).astype('<i8').reshape(4,1024,128)
        t=(47*i+37*j+31*k0+11)%1024
        pick=(i+j+k0)%4
        verify(k[k0,:t+1]@query[pick,t],v[k0,:t+1],raw[pick,t])
        av[:,4*k0:4*k0+4]=raw.transpose(1,0,2)
    assert stats[9]==32*1024*1025//2
    m.update(zip(('max_score','min_score','max_gap','shift','overflow_rows','correction','sum_correction',
                  'overflow','positive','causal','at_peak','possible'),stats))
    out,split=tr.down(av.reshape(1024,4096),O)
    assert maxmag(out)<<(p-34)<=lim['o_cap']
    m.update(increment=maxmag(out)<<(p-34),o_split=split)
    return out<<(p-34),m
def normalize(x,k,stage,j):
    h,z=direction(x,k,p)
    hist=np.zeros(25,dtype='<i8')
    data=np.zeros(8,dtype='<i8')
    assert h.flags.c_contiguous
    rc=lib.compress(*[a.ctypes.data for a in (x,h,z,hist,data)])
    assert not rc,(rc,stage,j)
    assert hist.sum()==1024 and not z[:,6].any()
    r=dict(history=names[j],arm=arm,stage=stage,k=k,max_state=maxmag(x))
    r.update(zip(('span','nonconstant','nonzero','bitmask','signed_out','jumps','peak','max_d'),data))
    r.update(('b'+str(i),a) for i,a in enumerate(hist))
    records.append(r)
    return h
states=integer(tr.X*4096)<<(p-12)
del tr.X
supports=[[] for _ in names]
masks=np.zeros((len(names),1<<21),dtype='<u8')
traces=[];records=[];bounds=[];audits=[]
for i in range(36):
    weights,gain,lim=compile_layer(i)
    bounds.append(lim)
    tr.magnitudes={id(w):maxmag(w) for w in weights}
    G,U,D=weights[-3:]
    for j,name in enumerate(names):
        x=states[j]
        h=normalize(x,1024,2*i,j)
        update,r=attention(h,weights,gain,lim,i,j,masks[j])
        mid=x+update
        h=normalize(mid,256,2*i+1,j)
        g=tr.project(h,G)
        assert maxmag(g)<=2**30
        tail=g[(g< -2224128)|(g>=4198400)]
        supports[j].append(np.unique(tail.astype('<i4')))
        f=tr.label(g)[1]
        y=tr.project(h,U)
        change,split=tr.down(y*f,D)
        assert maxmag(change)<=tr.bound(i,'single')
        t=(13*i+31*j)%1024;col=(17*i+7*j)%n
        assert sum(int(u)*int(v)*int(w) for u,v,w in zip(y[t],f[t],D[col]))==int(change[t,col])
        x[:]=mid+change
        assert maxmag(x)<2**57
        r.update(update=maxmag(change),gate=maxmag(g),up=maxmag(y),split=split,tail=len(tail),unique=len(supports[j][-1]),
            state=maxmag(x),state_sha256=sha(x))
        traces.append(r)
        del g,f,y,change,mid,update
    print(i+1,max(a['max_gap'] for a in traces[-8:]),sum(a['overflow'] for a in traces[-8:]),max(a['state'] for a in traces[-8:]),flush=True)
    del weights,G,U,D
    if i%4==3:
        save(stamp+'layers4',traces);save(stamp+'norm4',records);save(stamp+'bounds4',bounds)
for j,name in enumerate(names):
    z=states[j];h=normalize(z,1024,72,j).astype('<i4')
    ref=np.load(cache/(name+'.npz'))['raw'][0]
    err=z*2.**-p-ref
    union=np.unique(np.concatenate(supports[j]))
    gaps=np.flatnonzero(np.unpackbits(masks[j].view('u1'),bitorder='little')).astype('<i4')
    np.save(home/f'{stamp}gaps4-{name}-{arm}.npy',gaps)
    np.save(home/f'{stamp}keys4-{name}-{arm}.npy',union)
    np.savez(home/f'{stamp}end4-{name}.npz',ids=ids[j],ref=ref,**{arm:h})
    audits.append(dict(model=model,history=name,arm=arm,rel=np.sqrt(tr.magnitude(err)/tr.magnitude(ref)),
        neg=(union<0).sum(),pos=(union>0).sum(),max_gate=maxmag(union),gap_keys=len(gaps),max_tail=gaps.max(initial=0),
        tail_sha256=sha(union),gap_sha256=sha(gaps),state_sha256=sha(z),h_sha256=sha(h)))
save(stamp+'norm4',records);save(stamp+'addresses4',audits)
print('all rows',len(records)*1024,sum(r['causal'] for r in traces))
