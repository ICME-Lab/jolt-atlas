"""I0648 and I0650. Full 4B integer decoder with g26 attention and fine-pair FFN."""
import ctypes as ct,math,sys
import numpy as np
import trajectory as tr
from trajectory import bits,bf,maxmag,integer,direction,sha,save,home,cache,model,n,names,ids
from single import cauchy,cap,stat
assert tr.tag=='4' and tr.args.rope_theta==5000000
import csv,lzma
from single import out
mode=sys.argv[5] if len(sys.argv)>5 else 'full'
assert mode in ('full','carry','row','head')
stamp=mode
arm='g26' if mode in ('full','carry') else mode
J=2686977279
if mode=='carry':
    checks={(r['history'],int(r['depth'])):r for r in csv.DictReader((out/'fulllayers4.csv').open())}
    lists={(name,kind):[] for name in names for kind in ('raw','predict')}
    stream=lzma.open(out/'wordcounts4.csv.xz','wt',preset=3)
    log=csv.writer(stream,lineterminator='\n')
    log.writerow('history layer projection channel kind count min max center'.split())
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
def output_words(v):
    e=np.zeros(len(v),dtype='<i8')
    active=np.arange(len(v))
    for power in range(16):
        z=bits(v[active],16-power)
        good=(z.max(1)<32768)&(z.min(1)>=-32768)&(cauchy(z,J)<2147450880)
        e[active[good]]=power
        active=active[~good]
        if not len(active):break
    assert not len(active)
    if arm=='head':e[:]=np.repeat(e.reshape(-1,128).max(1),128)
    z=bits(v,(16-e[:,None])).astype('<i8')
    assert not stat(z)[2] and cauchy(z,J).max()<2147450880
    return z,e
def columns(z,h,w,j,i,key,lim):
    mat=w.astype('<i8')
    K=(mat+32768)>>16
    if j==0:
        lim[key+'_K']=np.count_nonzero(K)
        lim[key+'_res_cap']=int(((cauchy(mat-(K<<16),J)+32768)>>16).max())
        lim[key+'_K_cap']=int(cauchy(K,J).max())
    residual=z.copy()
    a,b=np.nonzero(K)
    for t in np.unique(b):
        r=a[b==t]
        residual[:,r]-=h[:,t,None]*K[r,t]
    t=(17*i+9*j)%1024
    assert np.array_equal(((mat-(K<<16))@h[t]+32768)>>16,residual[t])
    for kind,y in [('raw',z),('predict',residual)]:
        count=np.count_nonzero((y< -32768)|(y>=32768),axis=0)
        for r in np.flatnonzero(count):
            col=y[:,r]
            lo,hi=int(col.min()),int(col.max())
            center=max(hi-32767,0)+min(lo+32768,0)
            if hi-lo<=65535:assert lo-center>=-32768 and hi-center<32768
            log.writerow([names[j],i,key,r,kind,count[r],lo,hi,center if hi-lo<=65535 else ''])
        lists[names[j],kind].extend(count[count!=0].tolist())
def price():
    stats=[]
    for (name,kind),nums in lists.items():
        a=np.sort(np.array(nums,dtype='<i8'))[::-1]
        prior=int(a.sum())
        if kind=='raw':assert prior==sum(int(r[k+'_wide']) for r in checks.values() if r['history']==name for k in bases)
        for m in [0,1,2,4,8,16,32,64]:
            k=m*1024
            t=1 if len(a)<=k else a[k]+1
            sel=(a>=t)
            sparse=int(a[~sel].sum())
            cost=2*int(sel.sum())+5*sparse
            stats.append(dict(history=name,kind=kind,slots=k,prior=prior,active=len(a),threshold=t,
                              selected=sel.sum(),sparse=sparse,list_B=cost+4*216,best_sparse=a[k:].sum()))
    save('wordcolumns4',stats)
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
    rows=[];powers=[]
    for key in bases:
        v=w(key+'_proj')*before
        if arm=='g26':
            z,s=packed(v)
            e=np.zeros(len(v),dtype='<i8')
        else:
            z,e=output_words(v)
            s=np.zeros(n,dtype='u1')
            lim[key+'_exp_sha256']=sha(e)
            lim.update((key+'_e'+str(a),int((e==a).sum())) for a in range(16))
        powers.append(e)
        b=((cauchy(z,J)+32768)>>16)<<e
        lim[key+'_cap']=int(b.max());lim[key+'_shift']=int(s.max())
        lim[key+'_columns']=np.count_nonzero(s)
        lim[key+'_max']=maxmag(z)
        lim[key+'_sha256']=sha(z)
        rows.append(z)
    vb=np.repeat(b.reshape(8,128),4,axis=0).ravel()*mass
    olim=int(max(cap(o,vb)))<<(p-34)
    lim['o_cap']=olim
    assert olim+2**57<2**63
    return [w.astype(float) for w in (*rows,o,g,u,d)],gain,lim,powers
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
    C,S=cos[:y.shape[1]],sin[:y.shape[1]]
    numerator=np.concatenate([a*C-z*S,z*C+a*S],axis=-1)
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
def attention(h,weights,gain,lim,i,j,tail,powers):
    Q,K,V,O=weights[:4]
    y=[(tr.project(h,w)+32768)>>16 for w in (Q,K,V)]
    m=dict(history=names[j],depth=i+1,arm=arm)
    for key,z,w,e in zip(bases,y,(Q,K,V),powers,strict=True):
        if mode=='carry':columns(z,h,w,j,i,key,lim)
        if arm!='g26':
            m[key+'_word']=maxmag(z)
            assert m[key+'_word']<32768
        m[key]=maxmag(z<<e)
        m[key+'_wide']=stat(z)[2]
        assert m[key]<=lim[key+'_cap']
        t=(29*i+31*j)%1024
        assert np.array_equal((w[::311].astype('<i8')@h[t]+32768)>>16,z[t,::311])
        if arm!='g26':z<<=e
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
if __name__=='__main__':
    states=integer(tr.X*4096)<<(p-12)
    del tr.X
    supports=[[] for _ in names]
    masks=np.zeros((len(names),1<<21),dtype='<u8')
    traces=[];records=[];bounds=[];audits=[]
    for i in range(36):
        weights,gain,lim,powers=compile_layer(i)
        bounds.append(lim)
        tr.magnitudes={id(w):maxmag(w) for w in weights}
        G,U,D=weights[-3:]
        for j,name in enumerate(names):
            x=states[j]
            h=normalize(x,1024,2*i,j)
            update,r=attention(h,weights,gain,lim,i,j,masks[j],powers)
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
            if mode=='carry':assert {k:str(v) for k,v in r.items()}==checks[name,i+1]
            traces.append(r)
            del g,f,y,change,mid,update
        print(i+1,max(a['max_gap'] for a in traces[-8:]),sum(a['overflow'] for a in traces[-8:]),max(a['state'] for a in traces[-8:]),flush=True)
        del weights,G,U,D
        if i%4==3 and mode!='carry':
            save(stamp+'layers4',traces);save(stamp+'norm4',records);save(stamp+'bounds4',bounds)
    if mode=='carry':
        stream.close()
        save('wordbounds4',bounds)
        price()
        sys.exit()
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
