"""I0558. Propagate the two-digit FFN and prime ladder on all fixed requests."""
import hashlib,sys,subprocess,ctypes as ct
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parents[1]
work,out=map(Path,sys.argv[3:])
work.mkdir(parents=True,exist_ok=True)
out.mkdir(parents=True,exist_ok=True)
factor=(folder/'factor-direction/frozen.py').read_text()
cpp=factor[factor.index('radius=('):factor.index('src=work/')]
exec(cpp)
code=code.replace('8192<=R','7776<=R').replace('(h==8 || h==10)','(h==243 || h==256)').replace(
    'R=32<<h','R=32*h').replace('<<(h+12)','<<20').replace('q+h+12-32','q-12').replace('(h+27)/16','35/16')
src=work/'stage.cpp'
src.write_text(code)
subprocess.run(['clang++','-std=c++17','-Wall','-Wextra','-Werror','-O3','-dynamiclib','-fPIC',
    '-fsanitize=undefined','-fsanitize-trap=undefined',src,'-o',work/'stage.dylib'],check=True)
level=(folder/'level-history/quality.py').read_text()
exec(level[:level.index('\nstamp=')])
exec(level[level.index('def mat('):level.index('def prepare(')])
loader=ct.CDLL(str((work/'stage.dylib').resolve()))
loader.make.argtypes=[ct.c_int,ct.c_void_p]
loader.make.restype=ct.c_int64
arr=np.empty(1<<21,'<i8')
steps=arr[:loader.make(0,arr.ctypes.data)]
assert sha(steps[1:])==read('factor-direction/ladder.csv')[0]['sha256']
caps61={int(r['stage']):r for r in read('factor-direction/caps.csv')}
stamp=sha(Path(__file__).read_bytes()+level.encode()+script.encode()+factor.encode()+code.encode()+panel+
    Path(reg.__file__).read_bytes()+Path(cm.__file__).read_bytes())
cases={'split61':(256,61,'split'),'small61':(243,61,'split'),'trim61':(256,61,'trim'),
       'base61':(256,61,'base'),'split64':(256,64,'split')}
P=(1<<64)-59
def peak(w):return int(abs(w).max())
def radius(a):
    z=sum(int(i)**2 for i in a)
    return math.isqrt(z-1)+1 if z else 0
exec(factor[factor.index('def bound('):factor.index('def split(')])
def pack_split(w,r):
    t=np.floor(w.astype(float)*(256*r)+.5).astype('<i8')
    a=(t+r//2)//r
    d=t-r*a
    assert peak(a)<=32767 and (2*d>=-r).all() and (2*d<r).all()
    return (a.astype('<i2'),d.astype('i1'))
def env(w,x,b=1):
    return np.fromiter((math.isqrt(int(k)*x*x)//b for k in (w.astype('<i8')**2).sum(1)),'<i8')
def caps(Q,U,D,L,r,rule,op):
    v=(env(Q[2],L)+32768)>>16
    at=[z<<12 for z in bound(op,np.repeat(v.reshape(8,128),2,axis=0).reshape(-1))]
    g=env(Q[3],L)
    ff=[0]*1024
    for k,w in enumerate(D):
        mix=np.zeros(3072,'<i8')
        for i,t in enumerate(U):
            j=i+k
            if j==2 and rule!='split':continue
            div=1024*r**min(j,1)
            label=(g+div//2)//div
            f=env(t,L)
            a=env(t,L+16*r,r)
            hi=0 if rule=='base' else r//2 if j<2 else label
            lo=label if j<2 else 0
            assert peak(mix)+peak(a)*int(np.max(hi))+peak(f)*int(np.max(lo))<1<<63
            mix+=a*hi+f*lo
        ff=[a+(b<<2) for a,b in zip(ff,bound(w,mix))]
    return at,ff
def prepare(m):
    raw=reg.read(run.root)
    data,catalog,hashes=[],[],[]
    def digest(l,key,x):
        hashes.append(dict(layer=l,key=key,peak=peak(x),sha256=sha(x)))
    def store(x):
        y=mx.array(x)
        mx.eval(y)
        return y
    for i in range(28):
        def get(s):return raw(f'model.layers.{i}.'+s)
        op=reg.grid(get('self_attn.o_proj'),12)
        assert np.array_equal(op,np.array(m.weights[f'model.layers.{i}.self_attn.o_proj.weight']))
        base=[get(op)*get('input_layernorm' if j<3 else 'post_attention_layernorm')
            for j,op in enumerate(reg.names)]
        layer={}
        down=get('mlp.down_proj')
        for r in (61,64):
            D=pack_split(down,r)
            layer['d',r]=tuple(map(store,D))
            for k,x in enumerate(D):digest(i,f'd{r}_{k}',x)
        for b in (256,243):
            Q=[]
            for j,w in enumerate(base[:4]):
                p=18 if j<3 else 10
                x,_,_,h=reg.pack(w.astype(float)*256/b,p)
                if b==256:assert h==expected[i,reg.names[j],8,8+p]['sha256']
                Q.append(x)
                digest(i,f'{b}_{j}',x)
            layer[b]=tuple(map(store,Q))
            for r in ([61,64] if b==256 else [61]):
                U,D=(pack_split(x,r) for x in (base[4].astype(float)*256/b,down))
                layer[b,r]=tuple(map(store,U))
                for k,x in enumerate(U):digest(i,f'u{b}_{r}_{k}',x)
                for tag,(s,t,rule) in cases.items():
                    if b!=s or r!=t:continue
                    layer[tag]=[]
                    for k,a in enumerate(caps(Q,U,D,b*32+17,r,rule,op)):
                        # The first registered V/O reference uses 2^14. Here mass is 2^10.
                        stage=1+i*2+k
                        h=sha(np.array(a,'<i8'))
                        if tag=='split61':
                            if k:assert h==caps61[stage]['sha256']
                            else:assert sha(np.array(a,'<i8')<<2)==caps61[stage]['sha256']
                        record=dict(rule=tag,stage=stage,maximum=max(a),radius=radius(a),sha256=h)
                        catalog.append(record)
                        layer[tag].append(record)
        data.append(layer)
        if i%4==3:print('registered',i+1,flush=True)
    gammas={}
    for b in (256,243):
        x=reg.grid(raw('model.norm').astype(float)*256/b,10)
        if b==256:assert np.array_equal(x,np.array(m.weights['model.norm.weight']))
        digest(-1,f'final{b}',x)
        gammas[b]=store(x)
    write(out/'registration.csv',hashes)
    write(out/'caps.csv',catalog)
    return data,gammas

def labels():
    tables={}
    rows=[]
    grid=np.arange(-(16<<18),(16<<18)+1,dtype=float)/(1<<18)
    z=grid/(1+np.exp(-grid))
    for r in (61,64):
        v=[]
        for k in (-1,0,1):
            y=np.floor(z*(256*r**max(0,-k))/r**max(0,k)+.5).astype('<i4')
            assert np.all(abs(y)<=np.floor(abs(grid)*(256*r**max(0,-k))/r**max(0,k)+.5))
            if v:assert peak(v[-1]-r*y)<=r//2
            rows.append(dict(r=r,k=k,sha256=sha(y)))
            v.append(y)
        tables[r]=list(map(mx.array,v))
        mx.eval(*tables[r])
    write(out/'tables.csv',rows)
    return tables

def feed(H,A,G,U,D,r,rule,check):
    x=dot(H,G)
    L=16<<18
    ix=(mx.clip(x,-L,L)+L).astype(mx.int32)
    e=[]
    for k,y in zip((-1,0,1),tables[r],strict=True):
        den=1024*r**max(0,k)
        tail=(mx.maximum(x,0)*r**max(0,-k)+den//2)//den
        e.append(mx.where(x< -L,0,mx.where(x>L,tail,y[ix])).astype(mx.int64))
    u,d=[[a.astype(mx.int32) for a in pair] for pair in (U,D)]
    f=[dot(H,w) for w in u]
    p0,p1=f[0]*e[1]+f[1]*e[2],f[0]*e[2]
    if rule!='base':
        a=[dot(A,w) for w in u]
        c=[e[j]-r*e[j+1] for j in range(2)]
        p0=p0+a[0]*c[0]+a[1]*c[1]
        p1=p1+a[0]*c[1]+(a[1]*e[2] if rule=='split' else 0)
    down=[mat(z,w) for z,w in zip((p0,p1),d,strict=True)]
    y=sum(down)
    diag=mx.stack([mx.max(mx.abs(x)),mx.max(mx.abs(p0)),mx.max(mx.abs(p1)),
         mx.max(mx.abs(e[0]-r*e[1])),mx.max(mx.abs(e[1]-r*e[2])),
         mx.max(mx.abs(down[0])),mx.max(mx.abs(down[1]))])
    mx.eval(y,diag)
    a0=np.array(diag)
    assert max(a0[1:3])<1<<52 and max(a0[3:5])<=r//2 and max(a0[5:])<1<<59
    if check:
        verify(H,G,x)
        for w,z in zip(u,f):verify(H,w,z)
        for w,z,y0 in zip(d,(p0,p1),down):verify(z,w,y0)
        # Reconstruct the last row independently using J and A.
        X=np.array(x[-1],np.int64)
        E=[]
        for k,t in zip((-1,0,1),tables[r],strict=True):
            den=1024*r**max(0,k)
            v=np.where(X< -L,0,np.where(X>L,(X*r**max(0,-k)+den//2)//den,np.array(t)[X.clip(-L,L)+L]))
            E.append(v)
        J=np.array(H[-1],np.int64)-r*np.array(A[-1],np.int64)
        for k,val in enumerate((p0,p1)):
            total=0
            for i,w in enumerate(u):
                j=i+k
                if j==2 and rule!='split':continue
                W=np.array(w,np.int64)
                if rule=='base':total+=(W@np.array(H[-1],np.int64))*E[j+1]
                else:
                    total+=(W@np.array(A[-1],np.int64))*E[j]
                    if j<2:total+=(W@J)*E[j+1]
            assert np.array_equal(total,np.array(val[-1]))
    return np.array(y,np.int64),a0

def inference(m,data,seq,nt,tag,check):
    b,r,rule=cases[tag]
    L0=32*b
    t=len(seq)
    emb=m.weights['model.embed_tokens.weight']
    x=np.array(emb[mx.array(seq)],np.int64)<<22
    sig=hashlib.sha256()
    hist=[]
    prev=np.zeros(t,'<i8')
    def stage(cap):
        nonlocal prev
        k=len(hist)
        p=12 if k else 16
        y=np.empty((t,1024),np.int32)
        l=np.empty((t,22),'<i8')
        v=x<<(2 if k else 6)
        norm(p,b,t,v.ctypes.data,y.ctypes.data,l.ctypes.data)
        d,a=l[:,0],l[:,1]
        assert np.array_equal(steps[l[:,3]],d) and np.array_equal(steps[l[:,3]-1],a)
        assert np.array_equal((v+d[:,None]//2)//d[:,None],y)
        assert np.array_equal((y.astype('<i8')**2).sum(1),l[:,5]) and peak(y)<=L0
        A=(y+r//2)//r
        J=y-r*A
        exc=(A< -128)|(A>127)
        if r==61:
            bias=np.where(A.max(1)>120,8,-7) if b==256 else np.zeros(t,int)
            assert (A-bias[:,None]).min()>=-128 and (A-bias[:,None]).max()<=127
        assert (2*J>=-r).all() and (2*J<r).all()
        special=np.union1d([(37*k+b)%t],np.flatnonzero(l[:,8]+l[:,14]))
        for i in special:
            row=list(map(int,v[i]))
            def score_at(q):
                return (4295<<(22+2*p))+sum(w*w-(w-q*((w+q//2)//q))**2 for w in row)-(L0*q)**2
            assert score_at(int(a[i]))>0>=score_at(int(d[i]))
        if cap is None:cap=dict(maximum=peak(v),radius=max(map(radius,v)))
        old=prev*(L0+1)
        T,W=cap['maximum'],cap['radius']
        assert max(T,W)+int(old.max())+31*int(d.max())<1<<63
        budgets=[62*(T+int(i)+31*int(j))+61*int(j)*(1081311+(496 if b==256 else 0)) for i,j in zip(old,d)]
        energy=[(2**32-17)*int(j)-int(i)-W for i,j in zip(old,d)]
        sig.update(y)
        sig.update(l)
        hist.append(dict(rows=t,d_min=int(d.min()),d_max=int(d.max()),extra=int(exc.sum()),peak=peak(y),
            audit=len(special),corr=int((l[:,8]>0).sum()),fallback=int(l[:,14].sum()),support=int(l[:,8].sum()),
            wide=int((l[:,2]>16).sum()),rough=int(((d-a)*16384>=a).sum()),window=int(l[:,20].sum()),
            bits=int(l[:,2].sum()),weak_max=max(budgets) if r==61 else 0,energy_min=min(energy),
            energy_fail=sum(i<0 for i in energy),weak_fail=sum(i>=P for i in budgets) if r==61 else 0,
            x_peak=peak(v)))
        prev=d.copy() if k else (d+15)//16
        return mx.array(y),mx.array(A)
    m.mass_bits,m.A,m.exp=10,1024,exp
    m.inspect,m.skips,m.calls=True,0,0
    m.logs.clear()
    mask=mx.arange(t)[None,:]<=mx.arange(t)[:,None]
    peaks=[]
    y,A=stage(None)
    for i,layer in enumerate(data):
        Q,K,V,G=layer[b]
        att=f'model.layers.{i}.self_attn.'
        q,k,v=[rnd(dot(y,w),16).reshape(t,-1,128) for w in (Q,K,V)]
        q=m.rotary(m.norm(q,att+'q_norm'),0).transpose(1,0,2)
        k=m.rotary(m.norm(k,att+'k_norm'),0).transpose(1,0,2)
        vv=m.attention_output(q,k,v.transpose(1,0,2),mask).transpose(1,0,2).reshape(t,-1)
        w=m.weights[att+'o_proj.weight']
        a=mat(vv,w)
        mx.eval(a)
        chk=check and i in (0,27)
        if chk:verify(vv,w,a)
        x+=np.array(a,np.int64)
        y,A=stage(layer[tag][0])
        out0,peaks0=feed(y,A,G,layer[b,r],layer['d',r],r,rule,chk)
        x+=out0
        y,A=stage(layer[tag][1])
        peaks.append(peaks0)
    u=y[-nt:]*gammas[b]
    logits=qwen.dot(u[None],emb[None],shift=18)[0].astype(mx.float32)/1024
    mx.eval(logits)
    logs=np.array(m.logs)
    assert len(hist)==57 and len(logs)==28 and logs[:,6].min()>=0
    assert logs[:,8].max()<=1024<logs[:,9].min() and logs[:,15].max()==0
    row={}
    for key in hist[0]:
        f=max if key.endswith(('_max','peak')) else min if key.endswith('_min') else sum
        row[key]=f(h[key] for h in hist)
    row.update(gate_peak=int(np.max(peaks,axis=0)[0]),gap=int(logs[:,0].max()),
        overflow=int(logs[:,1].sum()),digest=sig.hexdigest())
    return logits,row

if __name__=='__main__':
    refmodel,init,_=run.build('base')
    m,_,_=cm.make('r20')
    tables=labels()
    data,gammas=prepare(m)
    exp=mx.array(table(10))
    rows=[]
    for i,(item,p,s) in enumerate(fixed):
        seq=(p+s)[:-1]
        path=work/f'case-{i}.json'
        group=[]
        if path.exists():
            old=json.loads(path.read_bytes())
            if old['stamp']==stamp:group=old['rows']
        if len(group)<len(cases):
            ref=lp(refmodel(seq,init(),len(s)))
            mx.eval(ref)
            for j,tag in enumerate(cases):
                if j<len(group):continue
                logits,x=inference(m,data,seq,len(s),tag,i==0)
                row=dict(family='grid',rule=tag,index=i,item=item,inputs=len(seq),targets=len(s))
                row.update(score(ref,lp(logits),s,ref0[item]))
                row.update(x)
                group.append(row)
                tmp=path.with_suffix('.part')
                tmp.write_text(json.dumps(dict(stamp=stamp,rows=group)))
                tmp.replace(path)
                del logits
            del ref
        assert all(r['item']==item and r['rule']==k for k,r in zip(cases,group,strict=True))
        rows.extend(group)
        print('complete',i+1,[(r['rule'],r['changed'],r['weak_fail'],r['energy_fail'],r['overflow']) for r in group],flush=True)
        mx.clear_cache()
        gc.collect()
    write(out/'items.csv',rows)
    sums=[]
    for tag in cases:
        rr=[r for r in rows if r['rule']==tag]
        t=dict(rule=tag)
        for k in list(rr[0])[4:]:
            if k in ('digest','pred_sha256'):continue
            if k in ('kl','nll','bf_nll'):
                t[k]=sum(r[k]*r['targets'] for r in rr)/17375
            else:
                f=max if k.endswith(('peak','_max','gap')) else min if k.endswith('_min') else sum
                t[k]=f(r[k] for r in rr)
        sums.append(t)
    write(out/'summary.csv',sums)
    # Paired contrasts against once24 and against the unrefined arm.
    draws=np.random.default_rng(3570).integers(0,64,(30000,64))
    trials=[]
    for base in ('once24','base61','split61'):
        ref=[r for r in (read('level-history/items.csv') if base=='once24' else rows) if r['rule']==base]
        for tag in cases:
            if tag==base:continue
            rr=[r for r in rows if r['rule']==tag]
            assert len(rr)==len(ref)==64 and all(int(x['item'])==int(y['item']) and int(x['targets'])==int(y['targets']) for x,y in zip(rr,ref))
            rec=dict(rule=tag,reference=base)
            n=np.array([r['targets'] for r in rr])
            for k in ('kl','nll','bf_nll','correct','changed','strong_changed'):
                v=np.array([float(x[k.removeprefix('bf_')])-float(y[k]) for x,y in zip(rr,ref)])
                v*=n if k.endswith('nll') or k=='kl' else 100
                rec[k]=v.sum()/n.sum()
                rec[k+'_lo'],rec[k+'_hi']=np.percentile(v[draws].sum(1)/n[draws].sum(1),[2.5,97.5])
            trials.append(rec)
    write(out/'paired.csv',trials)
