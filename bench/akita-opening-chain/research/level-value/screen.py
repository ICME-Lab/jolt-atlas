"""I0534. Multi-level V/O at one fine attention threshold on p1001."""
from pathlib import Path
import csv
prev=Path(__file__).resolve().parents[1]/'level-ffn'
code=(prev/'screen.py').read_text()
exec(code[:code.index('def cases():')]+code[code.index('def direction('):code.index('def audit(')])
code=(folder/'oblique-pair/scan.py').read_text()
exec(code[code.index('g0=np.array'):code.index('def verify(')])
dll=ct.CDLL(str((work/'mass.dylib').resolve()))
dll.put.restype=ct.c_int64
dll.put.argtypes=[ct.c_int]*2+[ct.c_void_p]*3
prior={(int(t['layer']),int(t['head'])):int(t['max_gap'])
       for t in csv.DictReader((out.parent/'head-balance/scores.csv').open())
       if t['mode']=='control' and t['h']=='8'}
def cases():
    for p in (14,16,18,20):
        yield 'rounded',18,12,p,0,0
    for E in (24,26,28,30,32):
        for p in (12,14,16):
            b=(E+2-p)//2
            yield 'plain',b,b,p,0,0
        for s,L in ((3,2),(2,3),(4,1)):
            for p in (8,10) if L>1 else (12,):
                b=(E+2-p-s*L)//2
                yield 'level',b,b,p,s,L
    for E in (28,30,32):
        b=(E+2-12-6)//2
        yield 'level',b,b,12,3,2
def fine(cfg):return cfg[3]+cfg[4]*cfg[5]
grids=sorted(cases(),key=fine)
ps=sorted({p+i*s for _,u,d,p,s,L in grids for i in range(L+1)})
tables={p:np.floor((1<<p)*np.exp(-np.arange(131072)/tau)+.5).astype('<i8') for p in ps}
checks=[]
for p,t in tables.items():
    assert t[0]==1<<p and t[-1]==0 and (t[:-1]>=t[1:]).all()
    pred=np.r_[(1<<p)+1,t[:-1]]
    assert (1911*(pred-t-1)<=t).all()
    for b in [z for z in ps if z>=p]:
        x=peak((t<<(b-p))-tables[b])
        assert 2*x<=1<<(b-p)
        checks.append(dict(p=p,b=b,peak=x,sha256=hashlib.sha256(t.astype('<i4')).hexdigest()))
reg.save(out,'checks',checks)
def qk(l,H,role):
    v=g[l,int(role=='k')].astype('<i8')
    a=np.hstack((co*v[0],co*v[1]))
    c=np.hstack((-si*v[1],si*v[0]))
    M=get(l,'self_attn.'+role+'_proj')*get(l,'input_layernorm')
    z=product(H,reg.pack(M,18)[0].astype(float)).astype('<i8')
    return [shaped(np.ascontiguousarray(x),a,c).astype(float) for x in np.split(z,z.shape[1]//128,axis=1)]
def sim(a,b):
    scores=np.array([t@b[j//2].T for j,t in enumerate(a)])
    prob=np.empty_like(scores)
    for j,t in enumerate(scores):
        z=np.where(tri,t,-np.inf)
        y=np.exp((z-z.max(axis=1,keepdims=True))/tau)
        prob[j]=y/y.sum(axis=1,keepdims=True)
    return scores,prob
def contract(m,v):
    return np.concatenate([x.astype(float,copy=False)@v[:,128*(j//2):128*(j//2+1)]
                          for j,x in enumerate(m)],axis=1)
def gaps(l,z,p):
    t=tables[p]
    ix=np.full(z.shape,131071,'<i4')
    maxgap=0
    for j,(x,y) in enumerate(zip(z,ix)):
        a=dll.put(n,p,x.ctypes.data,t.ctypes.data,y.ctypes.data)
        if p==20:assert prior[l,j]==a
        maxgap=max(maxgap,a)
    return ix,maxgap
def mass(l,ix,p,b,prob):
    m=tables[p][ix].astype('<i4')
    delta=(1<<p)-m.sum(2)
    diag=np.arange(n)
    if p==b:
        assert delta.min()>=0 and delta.max()<=1024+(1<<p)//1911
        f=np.r_[(1<<p)+1,tables[p][:-1]]
        assert np.all(f[ix].sum(2)>1<<p)
    m[:,diag,diag]+=delta
    assert np.all(m.sum(2)==1<<p)
    cap=int(np.abs(m).sum(2).max())
    assert cap<=(1<<p)+(0 if p==b else n-1)
    err=np.array([abs(t/(1<<p)-r).sum(1)/2 for t,r in zip(m,prob)])
    weights.append(dict(layer=l,p=p,b=b,max_gap=maxgap,negative=int((m[:,diag,diag]<0).sum()),
                   least=int(m[:,diag,diag].min()),mass=cap,tv=float(err.mean()),worst=float(err.max())))
    return m
def run(l,H,V,O,ref,common,ix,prob,kind,u,d,p,s,L):
    A,B=digits(V,u,s,L),digits(O,d,s,L)
    z=[product(H,t) for t in A]
    caps=[reg.envelope(t,8) for t in A]
    if kind=='rounded':
        z=[np.floor((z[0]+32768)/65536)]
        caps=[(caps[0]+32768)//65536]
    caps=[np.repeat(t.reshape(8,128),2,axis=0).ravel() for t in caps]
    E=(p+12 if kind=='rounded' else 8+u+d+p+s*L-10)
    blend=[np.zeros((n,2048)) for _ in range(L+1)]
    bound1=[np.zeros(2048,dtype='<i8') for _ in range(L+1)]
    for i in range(L+1):
        b=p+s*i
        mat=common if i==L else mass(l,ix,b,p+s*L,prob)
        cap=(1<<b)+(0 if i==L else n-1)
        for j in range(L+1-i):
            k=L-j-i
            assert peak(z[j])*cap+peak(blend[k])<1<<53
            assert int(caps[j].max())*cap+int(bound1[k].max())<1<<63
            blend[k]+=contract(mat,z[j])
            bound1[k]+=cap*caps[j]
        del mat
    val=np.zeros((n,n),'<i8')
    top=[0]*n
    for k,b in enumerate(B):
        top=[x+y for x,y in zip(top,bound(b,bound1[k]))]
        t=product(blend[k],b)
        assert peak(val)+peak(t)<1<<63
        val+=t.astype('<i8')
    # A second scalar contraction of one head output row and one output channel.
    ii=(301*l+67)%n
    oo=(91*l+576)%n
    check=0
    for i in range(L+1):
        b=p+s*i
        mat=tables[b][ix[:,ii]].copy()
        mat[:,ii]+=(1<<b)-mat.sum(1)
        for j in range(L+1-i):
            k=L-j-i
            row=np.concatenate([weight.astype(float)@z[j][:,128*(h//2):128*(h//2+1)]
                                   for h,weight in enumerate(mat)])
            check+=sum(int(x)*int(y) for x,y in zip(row,B[k][oo]))
    assert check==int(val[ii,oo])
    yy=np.ldexp(val.astype(float),-E)
    err=yy-ref
    sig=np.square(ref).sum()
    total=np.square(err).sum()
    return dict(layer=l,kind=kind,E=E,u=u,d=d,p=p,s=s,L=L,fine=p+s*L,sites=val.size,
        ref=sig,sse=total,weight_sse=np.square(yy-current).sum(),mass_sse=np.square(current-ref).sum(),
        relative=math.sqrt(total/sig),worst=float(abs(err).max()),peak=peak(val),cap=max(top),
        miss=sum(int(t>P-(1<<60)-1) for t in top),base_v=bits(A[0]),base_o=bits(B[0]),
        digest=hashlib.sha256(val).hexdigest())
def summary(data):
    rows=[]
    for args in grids:
        kind,u,d,p,s,L=args
        ts=[t for t in data if tuple(t[k] for k in ('kind','u','d','p','s','L'))==args]
        assert len(ts)==28
        N=sum(t['sites'] for t in ts)
        def rms(k):return math.sqrt(sum(t[k] for t in ts)/N)
        rows.append(dict(kind=kind,E=ts[0]['E'],u=u,d=d,p=p,s=s,L=L,fine=fine(args),sites=N,
                    rms=rms('sse'),weight=rms('weight_sse'),mass=rms('mass_sse'),
                    relative=rms('sse')/rms('ref'),median=float(np.median([t['relative'] for t in ts])),
                    worst=max(t['relative'] for t in ts),layer=max(ts,key=lambda t:t['relative'])['layer'],
                    cap=max(t['cap'] for t in ts),miss=sum(t['miss'] for t in ts),
                    base_v=max(t['base_v'] for t in ts),base_o=max(t['base_o'] for t in ts)))
    return sorted(rows,key=lambda r:(r['E'],r['L'],r['p']))
weights,data=[],[]
for l,x in enumerate(bounds.states(root/'p1001','p1001')):
    H=direction(x,8)
    z,prob=sim(qk(l,H,'q'),qk(l,H,'k'))
    V=get(l,'self_attn.v_proj')*get(l,'input_layernorm')
    O=get(l,'self_attn.o_proj')
    ref=contract(prob,H@V.T)@O.T*4
    ix=common=current=None
    last=-1
    for args in grids:
        b=fine(args)
        if b!=last:
            ix,maxgap=gaps(l,z,b)
            common=mass(l,ix,b,b,prob)
            current=np.ldexp(contract(common,H@V.T)@O.T,2-b)
            last=b
        data.append(run(l,H,V,O,ref,common,ix,prob,*args))
    reg.save(out,'layers',data)
    reg.save(out,'weights',list({(t['layer'],t['p'],t['b']):t for t in weights}.values()))
    print('layer',l,'rows',len(data),flush=True)
reg.save(out,'summary',summary(data))
