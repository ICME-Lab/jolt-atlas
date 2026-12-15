"""One S16 source and shared trace opening for a selected live layer."""
from pathlib import Path
import hashlib,struct,subprocess,time
import numpy as np
import torch
import dense as d, fixed, reunite as z, queries as q
from queries import M,L,B,S,N,e,j,r,m,eq,little,ZERO,add,mul,dot
from reunite import ints,sync,gpu
D=1024
def array(*shape):return torch.empty(shape,device='cuda',dtype=torch.int32)
def tx(*v):
    for b in v:assert proc.stdin.write(b)==len(b)
    proc.stdin.flush()
def rx(n):
    raw=proc.stdout.read(n)
    assert len(raw)==n,(n,len(raw),proc.poll())
    return raw
def prepare(pin):
    global proc,registry,base,layers,stats,keys
    assert hashlib.sha256(Path('trace.akita').read_bytes()).hexdigest()==q.catalog
    registry,stats,keys={},[],None
    layers=list(Path('layers.bin').read_bytes())
    base=q.install(pin,layers,registry)
    proc=subprocess.Popen(['./pool','prove'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def note(model,name,l,value):
    if name=='s' and l in layers:
        if not model.start:
            model.silu=torch.empty((L,1024,16384),device='cuda',dtype=torch.int16)
        assert value.shape==(model.batch*1024,16384)
        model.silu[model.start:model.start+model.batch].copy_(value.view(model.batch,1024,16384))
def commit(w):
    global keys
    tx(b'C')
    if keys is None:
        assert rx(1)==b'K'
        sk=d.upload(rx(2*S*D*8),'<i8')
        keys=[]
        for prime,f,g,scale in fixed.PRIMES:
            forward=fixed.roots(prime,f)
            inv=fixed.roots(prime,g)
            key=array(6,S,D,2)
            d.launch('keyT',6*S,1,sk,forward,key,prime)
            keys.append((prime,forward,inv,key,scale))
    fresh=sync()
    # Keep sixteen polynomials of transformed weights on device.
    x=array(16,B,S,D)
    scratch=array(16,B,6,32,D)
    result=array(2,M,B,6,D)
    for i in range(0,M,16):
        n=min(16,M-i)
        for t,(mod,forward,inv,key,scale) in enumerate(keys):
            d.launch('weight_transform',n*B*S,1,w[16*i:],forward,x,mod)
            d.launch('tilesT',n*128,1,x,key,scratch,mod)
            d.launch('imageT',n*B*6,1,scratch,inv,result[t,i],mod,scale)
    transformed=sync()
    tx(memoryview(result.cpu().numpy()).cast('B'))
    assert rx(1)==b'R'
    return rx(256),fresh,transformed

def seal(l,model):
    start=sync()
    routed,rp=q.parts(l)
    shape=sorted([a for a in z.shape(model.parameters,l) if a[1]],key=lambda a:a[0])
    assert [a[0] for a in shape]==list(range(49+int(routed)))
    route=ints(np.vstack(model.routes[-4:])) if routed else None
    if routed:assert route.shape==(24,1024)
    w=torch.zeros((16*M,N),device='cuda',dtype=torch.int16)
    flag=array(1).zero_()
    d.launch('sealT',4096,L,model.raw,model.compact,model.silu,model.wide,ints(shape),
             model.tables.cos,model.tables.sin,route,int(routed),w,flag)
    assert not flag.item()
    del model.silu
    made=sync()
    registry[l],fresh,transformed=commit(w)
    end=sync()
    d.log('trace commitment',l,round(end-start,3),round(fixed.memory()['allocated']/1e9,3))
    model.sealed=(w,dict(layer=l,encode_s=made-start,setup_s=fresh-made,transform_s=transformed-fresh,
        commit_s=end-transformed,before_s=end-start,reg=registry[l].hex()))
def reduce(w,coeff,tab,claims,st,routed):
    a=d.alloc(L*37*N)
    d.launch('factorsT',4096,L,w,coeff,a,routed)
    b=d.alloc(L*37*N//2)
    other=d.alloc(L*14*1024)
    partial=d.alloc(512*L*11)
    output=d.alloc(L*11)
    query=[]
    rounds=[]
    for step in range(20):
        time=int(step>=10)
        n=1024>>(step%10)
        size=n if time else n*1024
        degree=11 if time else 4
        chunks=min(512,(size//2+255)//256)
        d.launch('mixT',chunks,L*degree,a,tab,coeff,n,time,routed,None,0,partial)
        d.launch('mixT',1,L*degree,None,None,None,n,time,routed,partial,chunks,output)
        data=d.elems(output[:L*degree])
        row=[data[s*degree:(s+1)*degree] for s in range(L)]
        for i,z0 in enumerate(row):
            assert add(*z0[:2])==claims[i],('trace round',i,step,add(*z0[:2]),claims[i])
        rounds.append(row)
        st=j.group(st,row)
        x=r.draw(st)
        query.append(x)
        claims=[q.interp(t,x) for t in row]
        xs=d.gpu_e([x]*L)
        d.launch('busFold',(37*size//2+255)//256,L,a,37*size//2,xs,b)
        d.launch('pubT',4,L,tab,xs,time,n,other)
        a,b=b,a
        tab,other=other,tab
    return query[:10],query[10:],st,rounds
def product(w,st,t,u):
    table=d.alloc(16*M*1024)
    f=d.gpu_e(eq(u))
    d.launch('contractT',16*M*4,1,w,d.gpu_e(eq(t)),table)
    tmp=d.alloc(L*136)
    d.launch('evalT',136,L,table,f,tmp)
    data=d.elems(tmp)
    vals=[data[s*136:(s+1)*136] for s in range(L)]
    st=j.group(st,vals)
    lam=r.elements(st+b'planes',136)
    claims=[dot(lam,line) for line in vals]
    a=d.alloc(2*L*M*16384)
    d.launch('stackT',M*64,L,table,f,d.gpu_e(lam),a)
    st,b,ends,rounds,last=z.bus(a,M,16384,14,st,claims,False)
    output=d.elems(last)[1::2]
    values=output[:M]
    assert output==values*L
    for s in range(L):q.check_end(s,t,u,b,ends[s],values,lam)
    parts=d.alloc(M*4*128)
    d.launch('partsT',M*2,1,table,d.gpu_e(eq(b[:3]+b[10:12])),parts)
    payload=d.byte(parts.view(M,4,128,2).transpose(2,3).contiguous())
    return [vals]+rounds,values,q.statement(st,t,b,values),payload
def opening(w,statement,payload,check):
    tx(b'O',statement,payload)
    acc=[]
    while True:
        c=rx(1)
        if c==b'P':break
        assert c==b'Z'
        raw=rx(M*B*31)
        z0=array(S,D)
        d.launch('responseT',S,1,w,d.upload(raw),z0)
        host=z0.cpu().numpy()
        acc.append([int(host.min()),int(host.max())])
        assert int(np.max(np.abs(host.astype('i8'))))<=32768*31*M*B
        tx(memoryview(host).cast('B'))
        if check:
            chosen=3717
            x=w.view(M*B,S,D)[:,chosen].contiguous().cpu().numpy().astype('i8')
            shifts=np.frombuffer(raw,'u1').reshape(M*B,31).astype('i4')
            sign=np.where(shifts>=128,-1,1)
            k=(shifts&127)*8
            for a in [0,1,7,8,9,1016,1023]+list(range(11,1024,23)):
                v=x[np.arange(M*B)[:,None],(a-k)%1024]
                assert int(np.sum(sign*np.where(a<k,-v,v)))==int(host[chosen,a])
    assert acc
    n,=struct.unpack('<Q',rx(8))
    assert n<1<<20
    return rx(n),acc
def prove(l,model):
    w,info=model.sealed
    del model.sealed
    start=sync()
    time_vectors,point,inputs=model.ended
    points,poles,corr=model.incoming
    del model.ended,model.incoming
    routed=int(e.route(l))
    initial=[m.capitem(c,ZERO) for c in model.caps]
    st=j.group(q.scope(base,l,registry[l]),initial)
    mix=r.elements(st+b'trace',8)
    claims,ctrl=zip(*(q.factors(l,points[s],poles[s],corr[s],point,inputs[s],mix) for s in range(L)))
    coeff=gpu(ctrl)
    rows=gpu([eq(p[:10])+eq(p[10:20]) for p in points])
    tab=d.alloc(L*14*1024)
    d.launch('prepareT',4,L,w,coeff,rows,d.gpu_e(eq(point[:10])),time_vectors,routed,tab)
    begin=sync()
    u,t,st,rounds=reduce(w,coeff,tab,claims,st,routed)
    folded=sync()
    final,values,statement,payload=product(w,st,t,u)
    packed=sync()
    proof,scans=opening(w,statement,payload,l in (0,1,3))
    opened=sync()
    stream=[initial]+rounds+final
    assert [len(v[0]) for v in stream]==q.groups()
    blob=registry[l]+little(x for v in stream for row in v for x in row)+little(values)+proof
    assert len(blob)==q.record_bytes()+len(proof)
    (d.result/f'trace-{l}.bin').write_bytes(blob)
    info.update(equation_s=begin-start,local_s=folded-begin,packed_s=packed-folded,opening_s=opened-packed,
        after_s=opened-start,extra_s=info['before_s']+opened-start,proof=len(proof),archive=len(blob),
        session=statement[:32].hex(),responses=scans,**fixed.memory())
    stats.append(info)
    d.save('sealed.json',stats)
    d.log('trace opening',l,len(proof),round(info['extra_s'],3),round(info['allocated']/1e9,3))
    if l==layers[-1]:
        tx(b'Q')
        assert proc.wait(timeout=60)==0
        keys.clear()
