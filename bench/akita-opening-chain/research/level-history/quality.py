"""I0532–I0534. Truncated trilinear updates on the full 64-history panel."""
from pathlib import Path
folder=Path(__file__).resolve().parents[1]
base=folder/'prefix-history'
script=(base/'quality.py').read_text()
exec(script[:script.index('stamp=')])
exec(script[script.index('def table'):script.index('def weights')])
exec(script[script.index('def dot'):script.index('def measure')])
stamp=sha(b''.join(f.read_bytes() for f in (Path(__file__),base/'quality.py',base/'stage.cpp',
    folder/'discrete-radius/radius.cpp',Path(reg.__file__),Path(cm.__file__)))+panel)
past={(r['rule'],int(r['item'])):r for r in read('prefix-history/items.csv')}
# (E, attention h, optional virtual V/O tuple, Up/Down tuple). Tuples are (u,d,f,s,L).
F2={24:(8,8,4,3,2),26:(9,9,4,3,2),28:(9,9,6,3,2),30:(10,10,6,3,2),32:(11,11,6,3,2)}
cases={'replay':(28,10,None,(10,12,8,0,0)),
       'direct28':(28,10,None,(10,12,8,0,0)),
       'direct24':(24,10,None,(9,10,7,0,0)),
       'once24':(24,10,None,(9,9,5,3,1)),
       'once26':(26,10,None,(9,10,6,3,1))}
for E0 in (24,26,28):
    for h0 in (10,8):
        cases[f'round{E0}h{h0}']=(E0,h0,None,F2[E0])
for E0,b,p in [(24,6,8),(26,7,8),(26,6,10),(28,7,10),(28,8,8),(30,8,10),(32,9,10)]:
    cases[f'virtual{E0}p{p}']=(E0,8,(b,b,p,3,2),F2[E0])
for name,(E0,h0,a,b) in cases.items():
    for rule in (a,b):
        if rule:
            u,d,f,s,L=rule
            assert sum((u,d,f,s*L))-2==E0
def intgrid(x,b):
    z=x*(1<<b)
    return mx.where(mx.abs(z)>=(1<<23),z,mx.floor(z+.5)).astype(mx.int32)
def digits(x,b,s,L):
    code=intgrid(x,b+s*L)
    parts=[]
    for _ in range(L):
        y=rnd(code,s)
        parts.append(code-(y<<s))
        code=y
    return [code]+parts[::-1]
def integer(z,b):return (z+(1<<(b-1)))>>b
def mat(x,b):
    hi,lo=split(x,b)
    return (hi<<22)+lo
def prepare(m):
    weights=[]
    rows=[]
    raw=reg.read(run.root)
    def put(i,op,b,x):
        assert np.isfinite(x).all()
        rows.append(dict(layer=i,op=op,b=b,peak=float(abs(x).max()),sha256=sha(x)))
        v=mx.array(x)
        mx.eval(v)
        return v
    for i in range(28):
        def get(s):return raw(f'model.layers.{i}.'+s)
        data={}
        for j,op in enumerate(reg.names):
            g=get('input_layernorm' if j<3 else 'post_attention_layernorm')
            w=get(op)*g
            assert w.dtype==np.float32
            if j in (2,4):
                assert np.max(abs(w))*(1<<17)<1<<29
                data[j]=put(i,op,0,w)
            if j<3:
                for h in (8,10):
                    d,_,_,s=reg.pack(w,26-h)
                    if h==10:assert s==expected[i,op,h,26]['sha256']
                    data[j,h]=put(i,op,26-h,d)
            if j==3:
                d,_,_,s=reg.pack(w,10)
                assert s==expected[i,op,8,18]['sha256']
                data[j]=put(i,op,10,d)
            if j==4:
                d,_,_,s=reg.pack(w,10)
                assert s==expected[i,op,8,18]['sha256']
                data['old_u']=put(i,op,10,d)
        for j,op in enumerate(('self_attn.o_proj','mlp.down_proj'),5):
            w=get(op)
            assert np.max(abs(w))*(1<<17)<1<<29
            assert np.array_equal(reg.grid(w,12),np.array(m.weights[f'model.layers.{i}.{op}.weight']))
            data[j]=put(i,op,0,w)
        weights.append(data)
    write(out/'digests.csv',rows)
    return weights
def hostcheck(V,A,O,Q,K,ms,values,sums,n):
    # Independently recover the final live row of all sixteen heads.
    q,k=np.array(Q[:,-1],dtype=np.int64),np.repeat(np.array(K,dtype=np.int64),2,axis=0)
    logits=np.einsum('ik,ijk->ij',q,k)
    gaps=logits.max(1,keepdims=True)-logits
    u,d,p,s,L=A
    T=np.array(exps[p+s*L],dtype=np.int64)
    addr=[]
    for row in gaps:
        a,b=-1,32768
        while a+1<b:
            z=(a+b)//2
            if T[np.minimum(row+z,131071)].sum()>1<<(p+s*L):a=z
            else:b=z
        addr.append(row+b)
    addr=np.stack(addr)
    assert int(addr.max())<131072
    ref=[np.zeros(2048,'<i8') for _ in V]
    for i,w in enumerate(ms):
        table=np.array(exps[p+i*s],dtype=np.int64)
        m=table[addr]
        m[:,-1]+=(1<<(p+i*s))-m.sum(1)
        assert np.array_equal(m,np.array(w[:,-1]))
        for j in range(L+1-i):
            v=np.repeat(np.array(values[j],dtype=np.int64),2,axis=0)
            ref[L-i-j]+=np.einsum('ij,ijk->ik',m,v).ravel()
    for single,w,x in zip(ref,O,sums,strict=True):
        assert np.array_equal(single,np.array(x[-1]))
def attend(H,W,a,q,k,mask,t,stats,full):
    u,d,p,s,L=a
    V=digits(W[2],u,s,L)
    O=digits(W[5],d,s,L)
    vals=[dot(H,w) for w in V]
    v=[b.astype(mx.int32).reshape(t,8,128).transpose(1,0,2) for b in vals]
    sc=qwen.dot(q,k,wide=True)
    top=mx.max(mx.where(mask,sc,-(1<<62)),axis=-1,keepdims=True)
    gap=mx.where(mask,top-sc,131072).astype(mx.int32)
    b=p+s*L
    w,aux=cm.choose(inputs=[gap,exps[b]],grid=(32*16*t,1,1),threadgroup=(32,1,1),
        template=[('A',1<<b),('K',1)],output_shapes=[gap.shape,(16,t,5)],output_dtypes=[mx.int32,mx.int64])
    addr=gap+aux[:,:,0:1].astype(mx.int32)
    ix=mx.minimum(addr,131071)
    diag=mx.arange(t)[:,None]==mx.arange(t)[None,:]
    masses=[]
    for i in range(L):
        a1=exps[p+i*s][ix]
        offset=(1<<(p+i*s))-mx.sum(a1,axis=-1,keepdims=True)
        masses.append((a1+mx.where(diag,offset,0)).astype(mx.int32))
    masses.append(w)
    acc=[]
    for r in range(L+1):
        val=sum(qwen.dot(masses[r-j],v[j].transpose(0,2,1),wide=True) for j in range(r+1))
        acc.append(val.transpose(1,0,2).reshape(t,-1))
    sums=acc[::-1]
    updates=[mat(x,y) for x,y in zip(sums,O,strict=True)]
    z=sum(updates)
    m0=mx.stack([mx.max(mx.where(mask,addr,0)),mx.sum(mask&(addr>=131072)),
       mx.max(aux[:,:,1]),mx.min(aux[:,:,2]),mx.max(mx.abs(vals[0])),
       mx.max(mx.stack([mx.max(mx.abs(q0)) for q0 in vals])),
       mx.max(mx.stack([mx.max(mx.abs(q0)) for q0 in sums])),
       mx.max(mx.stack([mx.max(mx.abs(q0)) for q0 in updates])),
       mx.max(mx.stack([mx.max(mx.abs(mx.sum(q0,axis=-1)-(1<<(p+i*s)))) for i,q0 in enumerate(masses)]))])
    mx.eval(z,m0)
    row=np.array(m0)
    assert row[2]<=1<<b<row[3] and row[5]<1<<31 and row[6]<1<<52 and row[7]<1<<58 and row[8]==0
    stats.append(row[:2])
    if full:
        hostcheck(V,a,O,q,k,masses,v,sums,t)
        for x,w,u0 in zip(sums,O,updates):verify(x,w,u0)
        for w,y in zip(V,vals):verify(H,w,y)
    return z
def hidden(H,W,F,replay,full):
    u,d,f,s,L=F
    up=digits(W[4],u,s,L) if not replay else [W['old_u']]
    down=digits(W[6],d,s,L)
    G=dot(H,W[3])
    U=[dot(H,w) for w in up]
    if replay:
        r=rnd(G,10)
        a=16<<8
        labels=[mx.where(r<=-a,0,mx.where(r>=a,r,legacy[mx.clip(r,-a,a)+a])).astype(mx.int64)]
    else:
        a=16<<18
        ofs=(mx.clip(G,-a,a)+a).astype(mx.int32)
        labels=[mx.where(G < -a,0,mx.where(G>a,integer(G,18-b),tables[b][ofs])).astype(mx.int64)
                  for b in (f+s*i for i in range(L+1))]
    prod=[sum(U[j]*labels[L-k-j] for j in range(L+1-k)) for k in range(L+1)]
    parts=[mat(x,w) for x,w in zip(prod,down,strict=True)]
    y=sum(parts)
    aux=mx.stack([mx.max(mx.abs(G)),mx.max(mx.stack([mx.max(mx.abs(v)) for v in prod])),
        mx.max(mx.stack([mx.max(mx.abs(v)) for v in parts])),mx.sum(mx.abs(G)>(16<<18))])
    mx.eval(y,aux)
    info=np.array(aux)
    assert info[1]<1<<52 and info[2]<1<<58
    if full:
        verify(H,W[3],G)
        for w,t in zip(up,U):verify(H,w,t)
        for x,w,r in zip(prod,down,parts):verify(x,w,r)
    return y,info

def measure(m,data,seq,n,tag,full):
    global E
    t=len(seq)
    B0,ha,att_rule,ff_rule=cases[tag]
    p=B0-12
    D=1<<B0
    E=4295<<(2*B0-2)
    m.inspect,m.skips,m.calls=True,0,0
    m.mass_bits,m.A,m.exp=p,1<<p,exps[p]
    m.logs.clear()
    hist=[]
    sig=hashlib.sha256()
    peak_x=checks=0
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
    peaks=[]
    logs=[]
    steps=[]
    for i,W in enumerate(data):
        y,x=stage(x,ha)
        att=f'model.layers.{i}.self_attn.'
        q,k=[rnd(dot(y,W[j,ha]),16).reshape(t,-1,128) for j in (0,1)]
        q=m.rotary(m.norm(q,att+'q_norm'),0).transpose(1,0,2)
        k=m.rotary(m.norm(k,att+'k_norm'),0).transpose(1,0,2)
        check=full and i in (0,27)
        if att_rule:
            a=attend(y,W,att_rule,q,k,mask,t,logs,check)
        else:
            v=rnd(dot(y,W[2,ha]),16).reshape(t,8,128).transpose(1,0,2)
            vv=m.attention_output(q,k,v,mask).transpose(1,0,2).reshape(t,-1)
            w=m.weights[att+'o_proj.weight']
            a=mat(vv,w)
            if check:verify(vv,w,a)
            info=m.logs[-1]
            assert info[6]>=0 and info[8]<=m.A<info[9] and info[15]==0
            logs.append(info[:2])
        av=np.array(a,np.int64)
        x=update(x,av)
        y,x=stage(x,8)
        b,summary=hidden(y,W,ff_rule,tag=='replay',check)
        dv=np.array(b,np.int64)
        x=update(x,dv)
        peaks.append(summary)
        steps.append((int(abs(av).max()),int(abs(dv).max())))
    y,x=stage(x,10)
    u=y[-n:]*m.weights['model.norm.weight']
    logits=qwen.dot(u[None],emb[None],shift=20)[0].astype(mx.float32)/1024
    mx.eval(logits)
    logs=np.array(logs)
    a=np.concatenate(hist)
    assert len(hist)==57 and len(logs)==28
    d,prev,k,c,ref,S,M,second,corr,l1,high,peak,b,J,bad,r1,q,bits,pick,r2,count,width=a.T
    g,mx0,part,tail=np.array(peaks).T
    wide=int((k>16).sum())
    K=int(k.sum())
    rows=len(k)
    info=dict(rows=rows,wide=wide,k_min=int(k.min()),k_max=int(k.max()),k_sum=K,
          changed_d=int((d!=ref).sum()),corrections=int((corr>0).sum()),support=int(corr.sum()),
          high=int(high.sum()),peak=int(peak.max()),fallback=int(bad.sum()),window_leaves=int(count.sum()),
          early_bits=1024*K,residual_leaves=1024*(2*rows+wide),skip_slots=1024*(rows+wide),
          x_peak=peak_x,att_peak=max(r for r,s in steps),down_peak=max(s for r,s in steps),
          gate_peak=int(g.max()),prod_peak=int(mx0.max()),part_peak=int(part.max()),tail=int(tail.sum()),
          gap=int(logs[:,0].max()),overflow=int(logs[:,1].sum()),checks=checks,digest=sig.hexdigest())
    return logits,info

def evaluate():
    refmodel,init,_=run.build('base')
    m,_,_=cm.make('r20')
    data=prepare(m)
    rows=[]
    for index,(item,p,s) in enumerate(fixed):
        seq=(p+s)[:-1]
        t,n=len(seq),len(s)
        path=work/f'case-{index}.json'
        group=[]
        if path.exists():
            o=json.loads(path.read_bytes())
            if o['stamp']==stamp:group=o['rows']
        if len(group)<len(cases):
            ref=lp(refmodel(seq,init(),n))
            mx.eval(ref)
            for j,(tag,(B0,h0,V,F)) in enumerate(cases.items()):
                if j<len(group):continue
                logits,info=measure(m,data,seq,n,tag,index==0)
                row=dict(family='levels',rule=tag,index=index,item=item,inputs=t,targets=n,
                         scale=B0,h=h0,attention='/'.join(map(str,V)) if V else 'rounded',
                         ffn='/'.join(map(str,F)))
                row.update(score(ref,lp(logits),s,ref0[item]))
                row.update(info)
                if tag=='replay':
                    want=past['g18u18s8',item]
                    for k in ('pred_sha256','digest','gap','wide','corrections'):
                        assert str(row[k])==want[k],(k,row[k],want[k])
                    assert abs(row['nll']-float(want['nll']))<1e-6
                group.append(row)
                tmp=path.with_suffix('.part')
                tmp.write_text(json.dumps(dict(stamp=stamp,rows=group)))
                tmp.replace(path)
                del logits
            del ref
        assert all(r['item']==item and r['rule']==name for name,r in zip(cases,group,strict=True))
        old0={k:past['old',item].get(k,'') for k in group[0]}
        old0.update(family='levels',rule='old')
        rows.extend([old0]+group)
        print('complete',index+1,'fallback',sum(q['fallback'] for q in group),'overflow',
            sum(q['overflow'] for q in group),'peak',max(q['peak'] for q in group),flush=True)
        mx.clear_cache()
        gc.collect()
    return rows
if __name__=='__main__':
    exps={p:mx.array(table(p)) for p in range(8,21)}
    legacy=mx.array(activation(8))
    tables={}
    digests=[]
    grid=np.arange(-(16<<18),(16<<18)+1,dtype=float)/(1<<18)
    z=grid/(1+np.exp(-grid))
    for f in sorted({b[2]+i*b[3] for _,_,_,b in cases.values() for i in range(b[4]+1)}):
        a=np.floor(np.ldexp(z,f)+.5).astype('<i4')
        assert np.all(abs(a)<=np.floor(np.ldexp(abs(grid),f)+.5))
        tables[f]=mx.array(a)
        mx.eval(tables[f])
        digests.append(dict(f=f,sha256=sha(a)))
    del a,z,grid
    write(out/'tables.csv',digests)
    rows=evaluate()
    write(out/'items.csv',rows)
    sums=[]
    for tag in list(cases):
        rr=[r for r in rows if r['rule']==tag]
        total=lambda k:sum(r[k] for r in rr)
        avg=lambda k:sum(r[k]*r['targets'] for r in rr)/total('targets')
        r={k:rr[0][k] for k in ('rule','scale','h','attention','ffn')}
        for k in ('inputs','targets','changed','correct','strong','strong_changed','bf_correct'):r[k]=total(k)
        for k in ('nll','kl','bf_nll'):r[k]=avg(k)
        for k in list(rr[0])[list(rr[0]).index('rows'):]:
            if k=='digest':continue
            op=min if k.endswith('_min') else max if k.endswith(('_peak','_max')) or k in ('peak','gap') else sum
            r[k]=op(x[k] for x in rr)
        sums.append(r)
    write(out/'summary.csv',sums)
    import subprocess
    subprocess.run([sys.executable,'-B',str(folder/'norm-history/paired.py'),str(out)],check=True)
    print('checked',len(rows),len(sums))
