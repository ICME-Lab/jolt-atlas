"""I0523, I0525. Fixed complete prompts and responses, fresh updates throughout."""
import ctypes as ct, gc, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
folder=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(folder/d) for d in ('common-quality','folded-prefix')]
import registered as reg
import normalize as cm
from normalize import work,out,sha,run,read,write
qwen=cm.z.qwen
mx.set_cache_limit(512<<20)
panel=(work.parent/'answer-proof/fixed.json').read_bytes()
assert sha(panel)=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
fixed=json.loads(panel)
assert len(fixed)==64 and sum(len(s) for _,p,s in fixed)==17375
assert sum(len(p+s)-1 for _,p,s in fixed)==22956
old={int(r['item']):r for r in read('bounded-scale/items.csv') if r['rule']=='old'}
ref0={int(r['item']):r for r in read('swiglu-quality/items.csv') if r['mode']=='base'}
expected={(int(r['layer']),r['op'],int(r['h']),int(r['v'])):r for r in read('folded-prefix/weights.csv')}
code=(folder/'bounded-scale/scan.py').read_text()
exec(code[code.index('def lp'):code.index('def reference')])
c=(folder/'discrete-radius/frozen.py').read_text()
exec(c[c.index('def audit'):c.index('def save')])
B=65536
norm=ct.CDLL(str((work/'stage.dylib').resolve())).apply
norm.argtypes=[ct.c_int64]*3+[ct.c_void_p]*3
norm.restype=None
stamp=sha(b''.join(f.read_bytes() for f in (Path(__file__),Path(__file__).with_name('stage.cpp'),
          folder/'discrete-radius/radius.cpp',Path(reg.__file__),Path(cm.__file__)))+panel)
modes={'old':(20,10,24,26,8),'round':(20,10,24,26,8),'decoded':(20,10,24,26,8)}
for p,h in [(20,10),(20,8),(18,10),(16,10),(14,10)]:
    modes[f'p{p}h{h}']=(p,h,24,26,8)
for g in (16,18):
    for v,f in [(18,8),(20,8),(20,10),(22,8)]:
        modes[f'g{g}u{v}s{f}']=(v+f-10,8,g,v,f)
def table(p):
    u=np.floor((1<<p)*np.exp(-np.arange(131072)/cm.tau)+.5).astype('<i4')
    assert u[0]==(1<<p) and u[32768]==0 and (np.diff(u)<=0).all()
    return u
def activation(f):
    t=16<<f
    x=np.arange(-t,t+1)
    y=np.floor(x/(1+np.exp(-x/(1<<f)))+.5).astype('<i4')
    assert y[0]==0 and y[-1]==t and np.all(abs(y)<=abs(x))
    return y
def weights(m):
    raw=reg.read(run.root)
    data,digests={},[]
    for i in range(28):
        def get(k):return raw(f'model.layers.{i}.'+k)
        for op,gain in zip(reg.names,['input_layernorm']*3+['post_attention_layernorm']*2):
            w=get(op)*get(gain)
            rq={(10,26)} if op.startswith('self') else {
                (h,g if 'gate' in op else v) for p,h,g,v,f in modes.values()}
            for h,v in sorted(rq):
                key=(i,op,h,v)
                a,_,_,sig=reg.pack(w,v-h)
                assert sig==expected[key]['sha256']
                data[key]=mx.array(a)
                mx.eval(data[key])
                digests.append(dict(layer=i,op=op,h=h,v=v,sha256=sig))
        for op in ('mlp.down_proj','self_attn.o_proj'):
            t=reg.grid(get(op),12)
            assert np.array_equal(t,np.array(m.weights[f'model.layers.{i}.{op}.weight']))
            digests.append(dict(layer=i,op=op,h=0,v=12,sha256=sha(t)))
        if i%4==3:print('registered',i+1,flush=True)
    for op in ('model.embed_tokens','model.norm'):
        t=np.array(m.weights[op+'.weight'])
        orig=raw(op)
        for off in range(0,len(t),1024):
            assert np.array_equal(reg.grid(orig[off:off+1024],10),t[off:off+1024])
        del orig
        digests.append(dict(layer=-1,op=op,h=0,v=10,sha256=sha(t)))
    write(out/'digests.csv',digests)
    return data
def dot(a,w):return qwen.dot(a[None],w[None],wide=True)[0]
def rnd(x,b):return ((x+(1<<(b-1)))>>b).astype(mx.int32)
def split(x,w):
    a=dot((x>>22).astype(mx.int32),w)
    b=dot((x&((1<<22)-1)).astype(mx.int32),w)
    return a,b
def verify(x,w,y):
    # Exact checked host dot for the last position, one whole projection at a time.
    a=np.array(x[-1],np.int64)
    b=np.array(w,np.int64)
    cap=int(abs(b).max())*len(a)
    if int(abs(a).max())*cap<1<<63:
        want=b@a
    else:
        assert max(int(abs(a>>22).max()),1<<22)*cap<1<<63
        want=(b@(a>>22)).astype(object)*(1<<22)+(b@(a% (1<<22))).astype(object)
    assert np.array_equal(want,np.array(y[-1]))
def measure(m,data,seq,n,tag,full):
    global E
    t=len(seq)
    p,h,g,v,f=modes[tag]
    D=1<<(p+12)
    E=4295<<(22+2*p)
    virtual=g<24
    m.inspect,m.skips,m.calls=True,0,0
    m.mass_bits,m.A,m.exp=p,1<<p,exps[p]
    m.logs.clear()
    hist=[]
    sig=hashlib.sha256()
    peak_x=0
    checks=0
    def stage(x,b):
        nonlocal peak_x,checks
        assert x.shape==(t,1024) and x.dtype==np.int64 and x.flags.c_contiguous
        y=np.empty(x.shape,np.int32)
        log=np.empty((t,22),np.int64)
        norm(p,b,t,x.ctypes.data,y.ctypes.data,log.ctypes.data)
        visit=set(int(i) for i in np.flatnonzero(log[:,8]+log[:,14]))
        if full or len(hist) in (0,55,56):visit.add((37*len(hist)+b)%t)
        for i in visit:
            audit(32<<b,x[i],y[i],log[i,:12])
            d,a,k,C,_,S,M=map(int,log[i,:7])
            j=[(int(w)+a//2)//a-int(u) for w,u in zip(x[i],y[i])] if log[i,8] else []
            corr=sum(z*(2*(int(w)-a*int(u))-a*z) for w,u,z in zip(x[i],y[i],j))
            assert corr==log[i,13]
            if not log[i,14]:
                R=32<<b
                T=sum(int(u)*int(w) for w,u in zip(x[i],y[i]))
                upper=d*(R*R+S)+(-E//d)-2*T
                lower=2*T-a*(S+R*R)-(-E//a)-1+corr
                W=1<<(b+12)
                U=max(W-1,min(reg.limit(b)**2,R*R+(-E//(d*d))+W//2))
                A=(d-a)*(R*R+U-W+1)-(-E//a)+(-E//d)+corr
                N=1<<int(log[i,16])
                assert U-S==log[i,15] and upper>=0 and lower>=0 and N<=A<2*N
                assert [upper,lower,upper-A+N][int(log[i,18])]==log[i,19]<N
            checks+=1
        peak_x=max(peak_x,int(abs(x).max()))
        hist.append(log)
        sig.update(y)
        sig.update(log)
        return mx.array(y),log[:,0:1]*y if tag=='decoded' else x
    def update(x,z):
        assert int(abs(z).max())<1<<59
        y=x+z
        return ((y+D//2)//D)*D if tag=='round' else y
    emb=m.weights['model.embed_tokens.weight']
    x=np.array(emb[mx.array(seq)],np.int64)*D
    mask=mx.arange(t)[None,:]<=mx.arange(t)[:,None]
    att_pk=down_pk=act_pk=gate_pk=up_pk=mul_pk=above=below=neg16=0
    for i in range(28):
        layer=f'model.layers.{i}.'
        att=layer+'self_attn.'
        W=lambda key:m.weights[layer+key+'.weight']
        y,x=stage(x,10)
        a=[dot(y,data[i,op,10,26]) for op in reg.names[:3]]
        q,k,value=[rnd(b,16).reshape(t,-1,128) for b in a]
        q=m.rotary(m.norm(q,att+'q_norm'),0).transpose(1,0,2)
        k=m.rotary(m.norm(k,att+'k_norm'),0).transpose(1,0,2)
        av=m.attention_output(q,k,value.transpose(1,0,2),mask).transpose(1,0,2).reshape(t,-1)
        w=W('self_attn.o_proj')
        top,bot=split(av,w)
        step=(top<<22)+bot
        z=np.array(step,np.int64)
        if full and i in (0,27):
            for op,b in zip(reg.names[:3],a,strict=True):verify(y,data[i,op,10,26],b)
            verify(av,w,step)
        att_pk=max(att_pk,int(abs(z).max()))
        x=update(x,z)
        y,x=stage(x,h)
        gw,uw=data[i,reg.names[3],h,g],data[i,reg.names[4],h,v]
        raw_g,raw_u=dot(y,gw),dot(y,uw)
        gate=rnd(raw_g,g-f)
        up=raw_u if virtual else rnd(raw_u,16)
        lim=16<<f
        s=mx.where(gate<=-lim,0,mx.where(gate>=lim,gate,acts[f][mx.clip(gate,-lim,lim)+lim]))
        prod=s.astype(mx.int64)*up
        inp=prod if virtual else rnd(prod,8)
        w=W('mlp.down_proj')
        stats=mx.stack([mx.max(mx.abs(x0.astype(mx.int64))) for x0 in (s,gate,up,inp)]+
               [mx.sum(gate>=lim),mx.sum(gate<=-lim),mx.sum((inp>32767)|(inp< -32768))])
        if virtual:
            top,bot=split(inp,w)
            mx.eval(top,bot,stats)
            assert int(mx.max(mx.abs(top)).item())<1<<39
            step=(top<<22)+bot
        else:
            step=dot(inp,w)
            mx.eval(step,stats)
        z=np.array(step,np.int64)
        if full and i in (0,27):
            verify(y,gw,raw_g)
            verify(y,uw,raw_u)
            verify(inp,w,step)
        if not virtual:
            assert int(abs(z).max())<1<<(60-p)
            z<<=p
        down_pk=max(down_pk,int(abs(z).max()))
        x=update(x,z)
        sa,ga,ua,pa,hi,lo,ex=map(int,np.array(stats))
        act_pk,gate_pk,up_pk,mul_pk=map(max,(act_pk,gate_pk,up_pk,mul_pk),(sa,ga,ua,pa))
        above+=hi
        below+=lo
        neg16+=ex
    y,x=stage(x,10)
    u=y[-n:]*m.weights['model.norm.weight']
    logits=qwen.dot(u[None],emb[None],shift=20)[0].astype(mx.float32)/1024
    mx.eval(logits)
    logs=np.stack(m.logs)
    assert logs.shape==(28,18) and len(hist)==57
    assert np.all((logs[:,6]>=0)&(logs[:,8]<=m.A)&(m.A<logs[:,9])&
                  (logs[:,10]==0)&(logs[:,11]==0)&(logs[:,12]>=0)&(logs[:,14]<0)&(logs[:,15]==0))
    a=np.concatenate(hist)
    d,prev,k,c,ref,S,M,second,corr,l1,high,peak,b,J,bad,r1,q,bits,pick,r2,count,width=a.T
    K=int(k.sum())
    wide=int((k>16).sum())
    sz=t*28*3072
    rows=len(k)
    info=dict(rows=rows,second=int(second.sum()),changed_d=int((d!=ref).sum()),corrections=int((corr>0).sum()),
         support=int(corr.sum()),l1=int(l1.sum()),high=int(high.sum()),peak=int(peak.max()),wide=wide,
         k_min=int(k.min()),k_max=int(k.max()),k_sum=K,S_max=int(S.max()),M_max=int(abs(M).max()),d_max=int(d.max()),
         J_max=int(J.max()),fallback=int(bad.sum()),middle=int((pick==2).sum()),three=int((bits==2).sum()),
         selector_bits=int(bits.sum()),score_bits=int(q.sum()),score_min=int(q.min()),score_max=int(q.max()),
         window_leaves=int(count.sum()),window_early_bits=int(width.sum()),early_bits=1024*K,
         residual_leaves=1024*(2*rows+wide),implicit_low=rows*1024,
         skip_slots=1024*(rows+wide),x_peak=peak_x,att_peak=att_pk,down_peak=down_pk,gate_peak=gate_pk,
         act_peak=act_pk,up_peak=up_pk,mul_peak=mul_pk,above=above,below=below,product_wide=neg16,
         ff_sites=sz,ff_rounds=sz*(1 if virtual else 3),ff_bits=sz*(g-f if virtual else 40),
         gap=int(logs[:,0].max()),overflow=int(logs[:,1].sum()),checks=checks,digest=sig.hexdigest())
    return logits,info
def evaluate():
    base,init,_=run.build('base')
    m,fresh,t0=cm.make('r20')
    assert m.bits==10 and m.q==12 and m.K==1 and np.array_equal(t0,table(20))
    assert np.array_equal(np.array(m.gate_table),activation(8))
    data=weights(m)
    rows=[]
    for index,(item,p,s) in enumerate(fixed):
        seq=(p+s)[:-1]
        t,n=len(seq),len(s)
        path=work/f'case-{index}.json'
        group=[]
        if path.exists():
            x=json.loads(path.read_bytes())
            if x['source']==stamp:group=x['rows']
        if len(group)<len(modes):
            ref=lp(base(seq,init(),n))
            mx.eval(ref)
            for j,(mode,(a,h,g,v,f)) in enumerate(modes.items()):
                if j<len(group):continue
                if mode=='old':
                    m.inspect,m.skips,m.calls=False,0,0
                    m.mass_bits,m.A,m.exp=20,1<<20,exps[20]
                    m.counters.clear()
                    logits=m(seq,fresh(),t)[-n:]
                    info=dict(gap=int(mx.max(mx.stack(m.counters)).item()))
                    m.counters.clear()
                else:
                    logits,info=measure(m,data,seq,n,mode,index==0)
                row=dict(family='prefix',rule=mode,index=index,item=item,inputs=t,targets=n,p=a,h=h,g=g,v=v,f=f)
                row.update(score(ref,lp(logits),s,ref0[item]))
                row.update(info)
                if mode=='old':
                    want=old[item]
                    assert row['pred_sha256']==want['pred_sha256'] and row['gap']==int(want['gap'])
                    assert abs(row['nll']-float(want['nll']))<1e-6
                group.append(row)
                tmp=path.with_suffix('.part')
                tmp.write_text(json.dumps(dict(source=stamp,rows=group)))
                tmp.replace(path)
                del logits
            del ref
        assert all(r['item']==item and r['rule']==name for name,r in zip(modes,group,strict=True))
        rows.extend(group)
        print('complete',index+1,'fallback',sum(x.get('fallback',0) for x in group),
              'gap',max(x['gap'] for x in group),'peak',max(x.get('peak',0) for x in group),flush=True)
        if (index+1)%2==0:
            mx.clear_cache()
            gc.collect()
    return rows
if __name__=='__main__':
    exps={p:mx.array(table(p)) for p in [14,16,18,20]}
    acts={f:mx.array(activation(f)) for f in [8,10]}
    write(out/'tables.csv',[dict(family=k,b=b,sha256=sha(np.array(t))) for k,d in
                            [('mass',exps),('silu',acts)] for b,t in d.items()])
    rows=evaluate()
    row0=dict.fromkeys(rows[1],'')
    rows=[row0|r for r in rows]
    write(out/'items.csv',rows)
    sums=[]
    for tag in modes:
        rr=[r for r in rows if r['rule']==tag]
        total=lambda k:sum(r[k] for r in rr)
        avg=lambda k:sum(r[k]*r['targets'] for r in rr)/total('targets')
        r={k:rr[0][k] for k in ('rule','p','h','g','v','f')}
        for k in ('inputs','targets','changed','correct','strong','strong_changed','bf_correct'):r[k]=total(k)
        for k in ('nll','kl','bf_nll'):r[k]=avg(k)
        for k in list(rr[0])[list(rr[0]).index('rows'):]:
            if k=='digest' or rr[0][k]=='':continue
            op=min if k.endswith('_min') else max if k.endswith(('_peak','_max')) or k in ('peak','gap') else sum
            r[k]=op(x[k] for x in rr)
        sums.append(r)
    write(out/'summary.csv',[dict.fromkeys(sums[1],'')|r for r in sums])
    import subprocess
    subprocess.run([sys.executable,'-B',str(folder/'norm-history/paired.py'),str(out)],check=True)
    print('checked',len(rows),len(sums))
