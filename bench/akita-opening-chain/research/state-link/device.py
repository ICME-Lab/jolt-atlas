"""Delayed trace driver additions. Appended to the generated live module."""
import state as sw
from types import SimpleNamespace

def enroll(matrix,ids):
    global saved_source,requests,pinned,meta_e,previous,edges
    previous=None
    edges={}
    assert matrix.is_contiguous() and matrix.dtype==torch.int32 and matrix.shape==(sw.V,5120)
    requests=ids.tolist()
    start=sync()
    w=torch.zeros((16*M,N),device='cuda',dtype=torch.int16)
    d.launch('embedW',4<<18,1,matrix,w)
    encoded=sync()
    # Decode the physical table through a distinct tensor path and hash every real entry.
    check=hashlib.sha256()
    pieces=w[:160*16].view(16,5,2,16384,1024)
    for k in range(16):
        for a in range(0,16384,2048):
            b=pieces[k,:,:,a:a+2048]
            y=b[:,0].int()+32768+(b[:,1].int()<<16)
            x=y.transpose(0,1).contiguous().view(2048,5120)
            i=16384*k+a
            n=max(0,min(2048,sw.V-i))
            if n:
                assert torch.equal(x[:n],matrix[i:i+n])
                check.update(x[:n].cpu().numpy())
            if n<2048:assert not x[n:].any().item()
    assert check.digest()==sw.EMB
    assert not w[160*16:].any().item()
    checked=sync()
    reg,fresh,made=commit(w)
    end=sync()
    pinned=sw.pin(reg)
    (d.result/'embedding-pin.txt').write_text(pinned.hex()+'\n')
    saved_source=w,reg
    meta_e=dict(digest=check.hexdigest(),pin=pinned.hex(),encode_s=encoded-start,check_s=checked-encoded,
        setup_s=fresh-checked,transform_s=made-fresh,commit_s=end-made,registration_s=end-start,
        source_bytes=w.nbytes,**fixed.memory())
    d.save('embedding.json',meta_e)
    d.log('embedding registration',round(end-start,3),w.nbytes)

def row_weights(edge):
    f=eq(edge.f)
    return [mul(c,a) for c in edge.b for a in f]
def projected(w,f,right):
    tmp=d.alloc(L*1024)
    out=d.alloc(L)
    d.launch('linkW',1024,L,w,f,right,None,tmp)
    d.launch('linkW',1,L,None,f,right,tmp,out)
    return d.elems(out)
def open_embedding(edge,values):
    global saved_source
    w,reg=saved_source
    saved_source=None
    start=sync()
    n=1<<18
    u=d.alloc(n)
    d.launch('projectW',n,1,w,d.gpu_e(row_weights(edge)),u)
    buf=d.alloc(2*L*n).zero_()
    view=buf.view(L,2,n,2)
    view[:,0].copy_(u[None].expand(L,-1,-1))
    for s,tokens in enumerate(requests):
        weights=sw.aggregated(tokens,edge.t)
        ix=torch.as_tensor(list(weights),device='cuda',dtype=torch.long)
        view[s,1].index_copy_(0,ix,d.gpu_e(list(weights.values())))
    projected_at=sync()
    init=[[v] for v in values]
    st=j.group(sw.initial(edge.digest),init)
    st,p,ends,rounds,last0=z.bus(buf,1,n,18,st,values,False)
    reduced=sync()
    table=d.alloc(16*M*1024)
    d.launch('contractT',16*M*4,1,w,d.gpu_e(eq(p[:10])),table)
    b=edge.f+p[10:14]
    out=d.alloc(M)
    d.launch('valuesW',M,1,table,d.gpu_e(eq(b)),out)
    vault=d.elems(out)
    assert vault[160:]==[ZERO]*(M-160)
    result=sw.combine(edge.b,p,vault)
    assert d.elems(last0)[::2]==[result]*L
    parts=d.alloc(M*4*128)
    d.launch('partsT',M*2,1,table,d.gpu_e(eq(b[:3]+b[10:12])),parts)
    payload=d.byte(parts.view(M,4,128,2).transpose(2,3).contiguous())
    statement=q.statement(st,p[:10],b,vault)
    packed=sync()
    op=opening(w,statement,payload,True)
    next(op)
    try:next(op)
    except StopIteration as stop:proof,scans=stop.value
    else:raise AssertionError('embedding suspension')
    end=sync()
    blob=reg+little(x for stage in [init]+rounds for row in stage for x in row)+little(vault)+proof
    (d.result/'embedding.bin').write_bytes(blob)
    meta_e.update(projection_s=projected_at-start,token_s=reduced-projected_at,packed_s=packed-reduced,
        opening_s=end-packed,additional_s=end-start,archive=len(blob),proof=len(proof),responses=scans,
        session=statement[:32].hex(),**fixed.memory())
    d.save('embedding.json',meta_e)
    d.log('embedding opening',round(end-start,3),len(proof))
def disclose(x):
    global lastrows
    raw=d.byte(x[:,-1].contiguous())
    assert len(raw)==40960*L
    lastrows=[raw[i:i+40960] for i in range(0,len(raw),40960)]
    (d.result/'final.bin').write_bytes(raw)

def delay(l,model):
    global previous
    start=sync()
    cur=SimpleNamespace(sealed=model.sealed,incoming=model.incoming,ended=model.ended,pre=model.pre,
        slots=model.slots,caps=model.caps[:],evidence=model.evidence if l==47 else None)
    del model.sealed,model.incoming,model.ended,model.pre,model.slots,model.tags
    spec=sw.edge(sw.boundary(base,registry,pinned,l),ZERO)
    f=d.gpu_e(row_weights(spec)+eq(spec.t))
    values=projected(cur.sealed[0],f,0)
    if l:
        assert values==projected(previous.sealed[0],f,1),('residual mismatch',l)
    edges[l]=[spec._replace(value=v) for v in values]
    with (d.result/'edges.bin').open('ab') as stream:stream.write(little(values))
    if l==47:
        edges[48]=[sw.last(base,registry,s,raw) for s,raw in enumerate(lastrows)]
    cur.sealed[1]['boundary_s']=sync()-start
    if not l:open_embedding(spec,values)
    else:prove(l-1,previous)
    previous=cur
    if l==47:
        drain()
        prove(47,cur)
        previous=None
