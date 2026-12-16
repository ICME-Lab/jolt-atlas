"""I0539. Four independent label scales, two physical faces on each matrix."""
from pathlib import Path
import csv
folder=Path(__file__).resolve().parents[1]
q=(folder/'level-value/screen.py').read_text()
exec(q[:q.index('\ndef cases():')])
ff=(folder/'level-ffn/screen.py').read_text()
exec(ff[ff.index('def states():'):ff.index('def direction(')])
ps=list(range(17))
exec(q[q.index('tables='):q.index('def run(')])
def read(name):
    return list(csv.DictReader((out.parent/name/'layers.csv').open()))
oldF={(int(a['layer']),int(a['E'])):a for a in read('level-ffn')
      if a['L']=='1' and a['s']=='3' and (a['u'],a['d'],a['f'])==('9','9','5')}
oldV={(int(a['layer']),int(a['E'])):a for a in read('level-value') if a['L']=='1' and a['s']=='4'}
Fgrids=[(8,8,10),(9,9,10),(9,9,12),(10,10,12),(11,11,12)]
Vgrids=[(6,6,14),(7,7,14),(8,8,14),(7,7,16),(8,8,16),(9,9,16)]
def specs(role):
    for u,d,m in (Fgrids if role=='ffn' else Vgrids):
        for s,t in ((4,4),(5,5),(6,6),(4,6),(6,4)):
            yield u,d,m,s,t,'both'
        yield u,d,m,6,6,'omit'
        yield u,d,m,6,6,'byte'
    if role=='ffn':yield 9,9,8,3,3,'old'
    else:yield 7,7,16,4,4,'old'
def faces(w,e,s,move):
    r=1<<s
    m=np.floor(np.ldexp(w,e+s)+.5).astype('<i8')
    a=(m+r//2)>>s
    if move:
        k=np.where((m>=-128*r)&(m<=127*r),0,(m+128*r)//(255*r))
        h=255*k
        v=m-r*h
        l=np.maximum(-128,-((127-v)//(r-1)))
        z=np.minimum(127,(v+128)//(r-1))
        assert (l<=z).all()
        x=np.maximum(l,np.minimum(z,a-h))+h
    else:
        x=a
        b=a+m-r*a
        k=np.where((np.minimum(a,b)>=-128)&(np.maximum(a,b)<128),0,(np.minimum(a,b)+128)//16)
        h=16*k
    y=m-r*x
    assert peak(k)<32768 and peak(x-a)<=1
    assert (x-h).min()>=-128 and (x-h).max()<128
    assert (x+y-h).min()>=-128 and (x+y-h).max()<128
    assert np.array_equal(r*x+y,m)
    return [x.astype(float),y.astype(float)],int((x!=a).sum()),int((k!=0).sum()),peak(y)
def run(l,role,H,A,W,truth,info,cfg):
    u,d,m,s,t,rule=cfg
    E=u+d+m-2
    U,a,b,c=faces(A,u,s,rule=='byte')
    D,e,f,g=faces(W,d,t,rule=='byte')
    S=[product(H,w) for w in U]
    caps=[reg.envelope(w,8) for w in U]
    v=role=='vo'
    if v:
        caps=[np.repeat(t.reshape(8,128),2,axis=0).ravel() for t in caps]
        ix,prob,common=info
    else:ideal,Gmax=info
    width=2048 if v else 3072
    ii,oo=(301*l+67)%n,(91*l+576)%n
    check=0
    val=np.zeros((n,n),'<i8')
    top=[0]*n
    for j in (0,1):
        mix=np.zeros((n,width))
        cap=np.zeros(width,'<i8')
        for i in (0,1):
            if i*j and rule in ('old','omit'):continue
            p=m-i*s-j*t
            if v:
                mat=common if p==m else mass(l,ix,p,m,prob)
                scale=(1<<p)+(0 if p==m else n-1)
                assert peak(S[i])*scale+peak(mix)<1<<53
                mix+=contract(mat,S[i])
                mat0=tables[p][ix[:,ii]].copy()
                mat0[:,ii]+=(1<<p)-mat0.sum(1)
                outrow=np.concatenate([weight.astype(float)@S[i][:,128*(h//2):128*(h//2+1)]
                                     for h,weight in enumerate(mat0)])
                del mat
            else:
                mat=np.floor(np.ldexp(ideal,p)+.5)
                q0=1<<(18-p)
                scale=(Gmax+q0//2)//q0
                assert peak(S[i])*peak(mat)+peak(mix)<1<<53
                mix+=S[i]*mat
                outrow=(U[i]@H[ii])*mat[ii]
            assert peak(caps[i])*int(np.max(scale))+peak(cap)<1<<63
            cap+=caps[i]*scale
            check+=sum(int(x)*int(y) for x,y in zip(outrow,D[j][oo]))
        top=[x+y for x,y in zip(top,bound(D[j],cap))]
        add=product(mix,D[j])
        assert peak(val)+peak(add)<1<<63
        val+=add.astype('<i8')
    assert check==int(val[ii,oo])
    err=np.ldexp(val.astype(float),-E)-truth
    ref=float(np.square(truth).sum())
    sse=float(np.square(err).sum())
    dg=hashlib.sha256(val).hexdigest()
    if rule=='old':
        prior0=(oldV if v else oldF)[l,E]
        assert dg==prior0['digest'] and int(prior0['cap'])==max(top)
    return dict(layer=l,role=role,E=E,u=u,d=d,fine=m,s=s,t=t,rule=rule,
        sites=val.size,ref=ref,sse=sse,relative=math.sqrt(sse/ref),worst=float(abs(err).max()),peak=peak(val),
        cap=max(top),miss=sum(int(x>P-(1<<60)-1) for x in top),change=a+e,excess=b+f,d1=c,d2=g,digest=dg)
def summary():
    result=[]
    for role in ('ffn','vo'):
        for args in specs(role):
            rows=[x for x in data if x['role']==role and tuple(x[k] for k in ('u','d','fine','s','t','rule'))==args]
            if not rows:continue
            z=rows[0]
            r={k:z[k] for k in ('role','E','u','d','fine','s','t','rule')}
            r['layers']=len(rows)
            for k in ('sites','change','excess','miss'):r[k]=sum(x[k] for x in rows)
            for k in ('cap','peak','d1','d2'):r[k]=max(x[k] for x in rows)
            r.update(relative=math.sqrt(sum(x['sse']for x in rows)/sum(x['ref']for x in rows)),
                 median=float(np.median([x['relative'] for x in rows])),worst=max(x['relative'] for x in rows),
                 layer=max(rows,key=lambda v:v['relative'])['layer'])
            result.append(r)
    return result
data=[];weights=[]
for role in ('ffn','vo'):
    store=out/(role+'.csv')
    prior_rows=list(csv.DictReader(store.open())) if store.exists() else []
    done=max([int(r['layer']) for r in prior_rows],default=-1)
    assert len(prior_rows)==(done+1)*len(list(specs(role)))
    for row in prior_rows:
        data.append({k:(x if k in ('role','rule','digest') else float(x) if k in ('ref','sse','relative','worst') else int(x)) for k,x in row.items()})
    if role=='vo' and done>=0:weights=list(csv.DictReader((out/'weights.csv').open()))
    for l,x in (states() if role=='ffn' else enumerate(bounds.states(root/'p1001','p1001'))):
        if l<=done:continue
        H=direction(x,8)
        if role=='ffn':
            g0=get(l,'post_attention_layernorm')
            A=get(l,'mlp.up_proj')*g0
            W=get(l,'mlp.down_proj')
            gate=reg.pack(get(l,'mlp.gate_proj')*g0,10)[0]
            G=product(H,gate.astype(float))*(2.**-18)
            y=G/(1+np.exp(np.clip(-G,-16,16)))
            y[G < -16]=0
            y[G > 16]=G[G>16]
            ref=((H@A.T)*y)@W.T*4
            info=y,reg.envelope(gate,8)
        else:
            z,prob=sim(qk(l,H,'q'),qk(l,H,'k'))
            A=get(l,'self_attn.v_proj')*get(l,'input_layernorm')
            W=get(l,'self_attn.o_proj')
            ref=contract(prob,H@A.T)@W.T*4
        last=None
        for args in specs(role):
            m=args[2]
            if role=='vo' and m!=last:
                ix,maxgap=gaps(l,z,m)
                info=ix,prob,mass(l,ix,m,m,prob)
                last=m
            data.append(run(l,role,H,A,W,ref,info,args))
        if role=='vo':
            weights=list({tuple(int(t[k]) for k in ('layer','p','b')):t for t in weights}.values())
            reg.save(out,'weights',weights)
        reg.save(out,role,[r for r in data if r['role']==role])
        reg.save(out,'summary',summary())
        print(role,l,len(data),flush=True)
assert all(x['layers']==28 for x in summary())
