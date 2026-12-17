"""I0546. Two matrix digits and an independently refined direction."""
from pathlib import Path
folder=Path(__file__).resolve().parents[1]
parent=(folder/'two-faces/screen.py').read_text()
exec(parent[:parent.index('def read')].replace('range(17)','range(21)'))
exec(parent[parent.index('def faces'):parent.index('\ndef run(')])
import json, gc
sig=hashlib.sha256(Path(__file__).read_bytes()+parent.encode()+q.encode()+ff.encode()).hexdigest()
def rows(name):
    return list(csv.DictReader((out.parent/'two-faces'/(name+'.csv')).open()))
def matched(role):
    return {tuple(int(r[k]) for k in ('layer','u','d','fine','s','t'))+(r['rule'],):r for r in rows(role)}

def plans(role):
    if role=='ffn':
        cfg=[(6,6,8,5,5),(6,6,10,6,6),(7,7,8,5,5),(7,7,8,4,6),
             (8,8,8,4,4),(8,8,8,6,6),(9,9,8,3,3),(8,8,10,6,6),
             (8,8,10,4,6),(9,9,10,6,6)]
        for u,d,m,s,t in cfg:
            for j,rule in [(0,'base'),(3,'split'),(6,'split'),(6,'trim')]:
                yield u,d,m,s,t,j,rule
        yield 9,9,8,3,3,0,'trim'
    else:
        cfg=[(x,x,14,4,4) for x in (6,7,8,9)]+[(x,x,14,6,4) for x in (7,8)]
        for j in (0,3,6):
            for u,d,m,s,t in cfg:
                if j:yield u,d,m,s,t,j,'threshold'
                yield u,d,m,s,t,j,'split' if j else 'base'
        for j in (0,4):
            if j:yield 7,7,16,4,4,j,'threshold'
            yield 7,7,16,4,4,j,'split' if j else 'base'

def envelope(w,L,r):
    z=(w.astype('<i8')**2).sum(axis=1)
    v=np.fromiter((math.isqrt(L*L*int(x))//r for x in z),'<i8')
    return np.repeat(v.reshape(8,128),2,axis=0).reshape(-1) if vo else v
def rpeak(a):return int(np.max(a))
def add(z,a,b):
    assert rpeak(z)+rpeak(a)*rpeak(b)<1<<63
    z+=a*b

def run(cfg):
    u,d,m,s,t,j,rule=cfg
    E=u+d+m-2
    fine=m+j
    active=j if rule in ('split','trim') else 0
    r=1<<active
    U=faces(WU,u,s,False)[0]
    D=faces(WD,d,t,False)[0]
    S=[product(H,w) for w in U]
    A=np.floor((H+r//2)/r)
    J=H-r*A
    assert (2*J>=-r).all() and (2*J<r).all()
    top=[product(A,w) for w in U] if active else S
    low=[x-r*y for x,y in zip(S,top)]
    L=reg.limit(8)
    assert ((A*A).sum(1)*r*r<=(L+16*r)**2).all()
    full=[envelope(w,L,1) for w in U]
    hi=[envelope(w,L+16*r,r) for w in U] if active else full
    lo=[envelope(w,16*r,1) for w in U]
    ii,oo=(301*l+67)%n,(91*l+576)%n
    val=np.zeros((n,n),'<i8')
    total,delta=[0]*n,[0]*n
    check=0
    def coeff(p):
        if p<0:return None,0
        if vo:
            if p not in cache:cache[p]=mass(l,ix,p,fine,prob)
            return cache[p],(1<<p)+(0 if p==fine else n-1)
        q=1<<(18-p)
        return np.floor(np.ldexp(ideal,p)+.5),(maxg+q//2)//q
    def apply(f,x,lim):
        if f is None:return 0
        assert peak(x)*rpeak(lim)<1<<53
        return contract(f,x) if vo else f*x
    def at(f,x):
        if f is None:return 0
        if not vo:return f[ii]*x[ii]
        return np.concatenate([row[ii].astype(float)@x[:,128*(h//2):128*(h//2+1)]
                               for h,row in enumerate(f)])
    for k in (0,1):
        mix=np.zeros((n,2048 if vo else 3072))
        cap=np.zeros(mix.shape[1],'<i8')
        corr=np.zeros_like(cap)
        for i in (0,1):
            if i*k and rule=='trim':continue
            p=m-s*i-t*k
            a,aa=coeff(p+active)
            if a is None:continue
            f,bb=coeff(p) if active else (a,aa)
            diff=((n-1)*r if vo else r//2) if p>=0 else aa
            if active and not vo and f is not None:assert peak(a-r*f)<=diff
            z=apply(a,top[i],aa)
            if active:
                y=apply(f,low[i],bb)
                assert peak(z)+(peak(y) if f is not None else 0)<1<<53
                z+=y
                add(cap,lo[i],bb)
            add(cap,hi[i],aa)
            add(corr,full[i],bb)
            if active:add(corr,hi[i],diff)
            assert peak(z)+peak(mix)<1<<53
            mix+=z
            # Independent scalar contraction in the full-plus-difference form.
            base=at(f,S[i])
            want=at(a,top[i])-r*at(f,top[i])+base if active else base
            assert np.array_equal(want,z[ii])
            check+=sum(int(x)*int(y) for x,y in zip(want,D[k][oo],strict=True))
            del a,f,z
        total=[x+y for x,y in zip(total,bound(D[k],cap),strict=True)]
        delta=[x+y for x,y in zip(delta,bound(D[k],corr),strict=True)]
        piece=product(mix,D[k]).astype('<i8')
        assert peak(val)+peak(piece)<1<<63
        val+=piece
    assert check==int(val[ii,oo])
    err=np.ldexp(val.astype(float),-E)-truth
    ref=float(np.square(truth).sum())
    sse=float(np.square(err).sum())
    dg=hashlib.sha256(val).hexdigest()
    src='old' if j==0 and rule=='trim' else ('omit' if m<s+t else 'both')
    prev=prior2.get((l,u,d,m,s,t,src)) if j==0 else None
    if prev:
        assert dg==prev['digest'] and int(prev['cap'])==max(total)==max(delta)
    cap=[min(x,y) for x,y in zip(total,delta)]
    shift=max(0,26-E)
    return dict(layer=l,role=role,E=E,u=u,d=d,m=m,s=s,t=t,j=j,rule=rule,
         sites=val.size,ref=ref,sse=sse,relative=math.sqrt(sse/ref),worst=float(abs(err).max()),
         peak=peak(val),direct=max(total),difference=max(delta),cap=max(cap),
         shifted=max(cap)<<shift,miss=sum((x<<shift)>P-(1<<60)-1 for x in cap),
         replay=int(prev is not None),digest=dg)

def summary():
    groups={}
    for x in allrows:
        key=tuple(x[k] for k in ('role','E','u','d','m','s','t','j','rule'))
        groups.setdefault(key,[]).append(x)
    for group in groups.values():
        z=group[0]
        r={k:z[k] for k in ('role','E','u','d','m','s','t','j','rule')}
        r['layers']=len(group)
        for k in ('sites','miss','replay'):r[k]=sum(x[k] for x in group)
        for k in ('peak','cap','direct','difference','shifted'):r[k]=max(x[k] for x in group)
        r.update(relative=math.sqrt(sum(x['sse']for x in group)/sum(x['ref']for x in group)),
                 median=float(np.median([x['relative'] for x in group])),worst=max(x['relative'] for x in group),
                 layer=max(group,key=lambda v:v['relative'])['layer'])
        yield r

allrows,weights=[],[]
for role in ('ffn','vo'):
    vo=role=='vo'
    prior2=matched(role)
    for l,x in (enumerate(bounds.states(root/'p1001','p1001')) if vo else states()):
        path=work/f'{role}-{l}.json'
        if path.exists():
            stamp,data,old=json.loads(path.read_bytes())
            assert stamp==sig and len(data)==len(list(plans(role)))
        else:
            H=direction(x,8)
            if vo:
                sims,prob=sim(qk(l,H,'q'),qk(l,H,'k'))
                WU=get(l,'self_attn.v_proj')*get(l,'input_layernorm')
                WD=get(l,'self_attn.o_proj')
                truth=contract(prob,H@WU.T)@WD.T*4
            else:
                gain=get(l,'post_attention_layernorm')
                WU=get(l,'mlp.up_proj')*gain
                WD=get(l,'mlp.down_proj')
                gate=reg.pack(get(l,'mlp.gate_proj')*gain,10)[0]
                maxg=reg.envelope(gate,8)
                G=product(H,gate.astype(float))*2.**-18
                ideal=G/(1+np.exp(np.clip(-G,-16,16)))
                ideal[G < -16]=0
                ideal[G > 16]=G[G>16]
                truth=((H@WU.T)*ideal)@WD.T*4
            data=[]
            fine=None
            start=len(weights)
            for cfg in plans(role):
                if vo and fine!=cfg[2]+cfg[5]:
                    cache={}
                    fine=cfg[2]+cfg[5]
                    ix,maxgap=gaps(l,sims,fine)
                data.append(run(cfg))
            cache={}
            old=weights[start:]
            del weights[start:]
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps([sig,data,old]))
            tmp.replace(path)
        allrows.extend(data)
        weights.extend(old)
        reg.save(out,role,[r for r in allrows if r['role']==role])
        reg.save(out,'summary',list(summary()))
        if vo:reg.save(out,'weights',list({(r['layer'],r['p'],r['b']):r for r in weights}.values()))
        print(role,l,len(allrows),flush=True)
        gc.collect()
assert all(r['layers']==28 for r in summary()) and sum(r['replay'] for r in allrows)>=28*6
