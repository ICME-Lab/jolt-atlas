"""Specialize the exact checked last-decision package. Keep its signing pool."""
from pathlib import Path
import hashlib,io,sys,tarfile
here=Path(__file__).resolve().parent
def edit(raw,*edits):
    code=raw.decode()
    for a,b in edits:
        assert a in code,a
        code=code.replace(a,b)
    compile(code,'worker','exec')
    return code.encode()
def queries(raw):
    return edit(raw,('I0257','I0258'),('150','155'),
        ('decision as hd','decision as hd, router as u0'),
        ("        return st,r.elements(st,2)", "        st=u0.bind(st,l,s)\n        return st,r.elements(st,2)"),
        ('z=vals[143:]','z=vals[143:150]'),
        ('    for i,k in enumerate(lam):','''    for i,k in enumerate(lam):
        if i>=150:
            h,c=u0.blocks[i-150]
            m0,offset=divmod(s*143+h,16)
            q=mul(overlap(u[:7],b[:7]),eq(b[7:10])[c])
            claim=add(claim,mul(mul(k,q),mul(y[offset],values[m0])))
            continue'''),
        ('    v=add(v,goal)', '''    router=u0.weights(l,s,p,pole,r.elements(st+b'trace',8)[0],st)
    v=add(add(v,goal),router[0])'''),
        ('    if head is not None:local=', '''    if l%2:local=add(local,u0.terminal(router,u,t,p,vals))
    if head is not None:local='''))
def driver(raw):
    return edit(raw,('150','155'),('little,ZERO,add','little,ZERO,ONE,add'),('41*N','42*N'),('41*size','42*size'),('21*1024','22*1024'),
        ('decision as hd','decision as hd, router as u0'),
        ('def note(model,name,l,value):','''def note(model,name,l,value):
    if l is not None and l%2 and name in ('lr','sc','xr'):
        sl=slice(model.start,model.start+model.batch)
        if name=='lr':
            if not model.start:
                model.rlog=torch.empty((L,1024,128),device='cuda',dtype=torch.int64)
                model.rscale=torch.empty((L,1024),device='cuda',dtype=torch.int32)
                model.rx=torch.empty((L,1024,5120),device='cuda',dtype=torch.int16)
            model.rlog[sl].copy_(value.view(-1,1024,128))
        if name=='sc':model.rscale[sl].copy_(value.view(-1,1024))
        if name=='xr':model.rx[sl].copy_(value.view(-1,1024,5120))'''),
        ("    if l==47:\n        global choices", """    model.tags=None
    if routed:
        winner,index=model.rlog.max(dim=2)
        compact=model.compact.view(L,4,1024,5120)
        assert torch.equal(model.rx,compact[:,3]) and torch.equal(index,route.long())
        assert torch.equal(model.tables.sigmoid,ints(u0.SCALE).long())
        assert torch.equal(model.rscale,model.tables.sigmoid[winner+16384].int())
        for j in range(0,L,4):
            expect=(model.rscale[j:j+4,:,None]*compact[j:j+4,2].int()+32768)>>16
            assert torch.equal(expect,model.rx[j:j+4].int())
        model.tags=torch.stack((winner.int(),route,model.rscale),dim=2).contiguous()
        d.launch('recordU',512,L,w,model.tags,model.rlog,flag)
        raw=d.byte(winner.short().contiguous())
        assert len(raw)==L*2048
        with (d.result/'routes.bin').open('ab') as f:f.write(raw)
        for s in range(L):u0.register(l,s,raw[2048*s:2048*(s+1)])
        d.log('route checked',l,L*1024,model.rx.numel(),int(winner.min()),int(winner.max()))
        del model.rx,model.rscale,model.rlog,expect
    if l==47:
        global choices"""),
        ('st,routed,decision):','''st,routed,decision,routers):
    mask=ONE
    if routed:
        src=d.alloc(23*L*(1<<17))
        dest=d.alloc(23*L*(1<<16))
        d.launch('setupU',512,L,w,gpu([item[2] for item in routers]),src)'''),
        ('        row=[data[s*degree:(s+1)*degree] for s in range(L)]','''        if routed:
            if 7<=step<10:
                delta=[q.scale(v,1-k) for v in prev for k in range(degree)]
            else:
                n0=size if time else size//8
                chunks0=min(256,(n0//2+255)//256)
                d.launch('evalU',chunks0,L*degree,src,coeff,n0,degree,None,0,partial)
                d.launch('evalU',1,L*degree,None,coeff,n0,degree,partial,chunks0,output)
                delta=[mul(v,mask) for v in d.elems(output[:L*degree])]
            data=[add(a,b) for a,b in zip(data,delta,strict=True)]
        row=[data[s*degree:(s+1)*degree] for s in range(L)]'''),
        ('        xs=d.gpu_e([x]*L)','''        xs=d.gpu_e([x]*L)
        if routed:
            if 6<=step<9:
                prev=[q.interp(delta[s*degree:(s+1)*degree],x) for s in range(L)]
            if 7<=step<10:
                mask=mul(mask,q.sub(ONE,x))
            else:
                d.launch('busFold',(23*n0//2+255)//256,L,src,23*n0//2,xs,dest)
                src,dest=dest,src'''),
        ("    f=d.gpu_e(eq(u))","    f=d.gpu_e(eq(u)+eq(u[:7]))"),
        ("    coeff=gpu([a+b for a,b in zip(ctrl,extra,strict=True)])",
         """    routers=[u0.weights(l,s,points[s],poles[s],mix[0],st) for s in range(L)]
    claims=[add(v,y[0]) for v,y in zip(claims,routers,strict=True)]
    coeff=gpu([a+b+y[1] for a,b,y in zip(ctrl,extra,routers,strict=True)])"""),
        ("for x in bt.public(tc,rnd)),[]) for tc in tables])",
         "for x in bt.public(tc,rnd)),[])+(y[3] or [ZERO]*1024) for tc,y in zip(tables,routers,strict=True)])"),
        ('reduce(w,coeff,tab,claims,st,routed,extra)','reduce(w,coeff,tab,claims,st,routed,extra,routers)'))
def package(prior,work):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/last-decision/inputs.sha256').read_bytes()
    files={}
    for row in manifest.decode().splitlines():
        h,name=row.split()
        files[name]=(prior/name).read_bytes()
        assert hashlib.sha256(files[name]).hexdigest()==h
    files['model.ptx']=(work/'model.ptx').read_bytes()
    files['router.py']=(here/'router.py').read_bytes()
    files['queries.py']=queries(files['queries.py'])
    files['live.py']=driver(files['live.py'])
    files['dense.py']=edit(files['dense.py'],('evalD".split()','evalD recordU setupU evalU".split()'))
    files['worker.py']=edit(files['worker.py'],('import fixed,sweep,low','import fixed,sweep,low,router'),
        ('[q[2] for q in roles]','router.heights(l)'))
    files['walk.py']=edit(files['walk.py'],('import torch','import torch,router'),
        ('ints(z.shape(model.parameters,l))','ints(router.shape(l,z.shape(model.parameters,l)))'),
        ('[t[2] for t in low.roles[l]]','router.heights(l)'),
        ("model.tables.sin,tmp)", "model.tables.sin,tmp,w[143*s:],model.tags[s:] if l%2 else None)"))
    files['reunite.py']=edit(files['reunite.py'],
        ('def prove(l,model):','''def prove(l,model):
    import router
    packed=model.sealed[0]'''),
        ('meta=ints(shape(model.parameters,l))','meta=ints(router.shape(l,shape(model.parameters,l)))'),
        ('meta,co,si,model.words)','meta,co,si,model.words,packed[143*offset:],model.tags[offset:] if l%2 else None)'),
        ('co,si,inv,gpu(coeff),None,0,tmp)','co,si,inv,gpu(coeff),packed,model.tags,None,0,tmp)'),
        ('1,L,None,None,None,None,None,None,tmp,2048,c)','1,L,None,None,None,None,None,None,None,None,tmp,2048,c)'))
    for k,v in files.items():
        if k.endswith('.py'):compile(v,k,'exec')
    files['inputs.sha256']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in files.items()).encode()
    (work/'inputs.sha256').write_bytes(files['inputs.sha256'])
    with tarfile.open(work/'bundle.tar','w:xz',preset=3) as ar:
        for name,raw in files.items():
            f=tarfile.TarInfo(name)
            f.mode=0o755 if name in ('pool','opening') else 0o644
            f.size=len(raw)
            ar.addfile(f,io.BytesIO(raw))
    print('archive',len(files),hashlib.sha256((work/'bundle.tar').read_bytes()).hexdigest())
if __name__=='__main__':package(*map(Path,sys.argv[1:]))
