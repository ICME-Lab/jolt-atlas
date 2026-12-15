"""Build the delayed-state worker from the audited I0258 archive."""
from pathlib import Path
import hashlib,io,sys,tarfile
here=Path(__file__).resolve().parent
catalog='be18eecfeb32ec2e4bc277e23cae1e9a3607ebfbc4d7c95590339a04189a0a31'
def edit(raw,*edits):
    code=raw.decode()
    for a,b in edits:
        assert a in code,a
        code=code.replace(a,b)
    compile(code,'worker','exec')
    return code.encode()
def queries(raw):
    return edit(raw,('I0258','I0259'),('24,215,4','24,237,4'),
        ('6b991aede0892c9cfe8f38e41e2801c209d6aa926db1b5d9a7096978bb2533b4',catalog),
        ('143','158'),('vals[133:158]','vals[133:143]'),('150','165'),('155','170'),
        ('router as u0','router as u0, state as sw'),('tc,head=None):','tc,head,pair):'),
        ('m.capitem(bt.link(cap,tc),ZERO)','m.capitem(sw.link(bt.link(cap,tc),pair),ZERO)'),
        ('v=add(add(v,goal),router[0])','''weights=sw.weights(st,pair)
    v=add(add(add(v,goal),router[0]),weights[0])'''),
        ('    if l%2:local=', '    local=add(local,sw.terminal(st0,pair,u,t,vals))\n    if l%2:local='),
        ('    st,v,u=rows(st,v,10,3)','    st0=st\n    st,v,u=rows(st,v,10,3)'))
def router(raw):
    return edit(raw,('vals[143:150]','vals[158:165]'),('vals[150]','vals[165]'),
        ('vals[151]','vals[166]'),('vals[152:155]','vals[167:170]'))
def driver(raw):
    src=edit(raw,('155','170'),('42*N','44*N'),('42*size','44*size'),('22*1024','26*1024'),
        ("        drain()\n        tx(b'C')","        tx(b'C')"),
        ('def seal(l,model):\n    start=sync()', '''def seal(l,model):
    if pending is not None:drain()
    torch.cuda.empty_cache()
    start=sync()'''),
        ('    model.tags=None','''    d.launch('stateW',4096,L,w,model.entered,model.exited,flag)
    del model.entered,model.exited
    model.tags=None'''),
        ('    initial=[m.capitem(bt.link(c,tc),ZERO) for c,tc in zip(model.caps,tables,strict=True)]',
         '''    pair=list(zip(edges[l],edges[l+1],strict=True))
    initial=[m.capitem(sw.link(bt.link(c,tc),a),ZERO) for c,tc,a in zip(model.caps,tables,pair,strict=True)]'''),
        ('    coeff=gpu([a+b+y[1] for a,b,y in zip(ctrl,extra,routers,strict=True)])',
         '''    links=[sw.weights(st,z0) for z0 in pair]
    claims=[add(c,z0[0]) for c,z0 in zip(claims,links,strict=True)]
    coeff=gpu([a+b+y[1]+z0[1] for a,b,y,z0 in zip(ctrl,extra,routers,links,strict=True)])'''),
        ('(y[3] or [ZERO]*1024) for tc,y in zip(tables,routers,strict=True)',
         '(y[3] or [ZERO]*1024)+z0[2] for tc,y,z0 in zip(tables,routers,links,strict=True)'))
    return src+b'\n'+(here/'device.py').read_bytes()
def package(prior,work):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/router-ranges/inputs.sha256').read_bytes()
    files={}
    for row in manifest.decode().splitlines():
        h,name=row.split()
        files[name]=(prior/name).read_bytes()
        assert hashlib.sha256(files[name]).hexdigest()==h
    files['pool']=(work/'linux/pool').read_bytes()
    files['model.ptx']=(work/'model.ptx').read_bytes()
    files['trace.akita']=(work/'local/trace.akita').read_bytes()
    assert hashlib.sha256(files['trace.akita']).hexdigest()==catalog
    files['state.py']=(here/'state.py').read_bytes()
    files['queries.py']=queries(files['queries.py'])
    files['router.py']=router(files['router.py'])
    files['live.py']=driver(files['live.py'])
    files['dense.py']=edit(files['dense.py'],('evalU".split()', 'evalU stateW embedW projectW linkW valuesW".split()'))
    files['walk.py']=edit(files['walk.py'],('143*s','158*s'))
    files['reunite.py']=edit(files['reunite.py'],('143*offset','158*offset'),
        ('    worker.L=4 if l==47 else 6 if l%2 else 8',
         '''    torch.cuda.empty_cache()
    worker.L=3 if l==47 else 4 if l%2 else 6'''))
    files['inside.py']=edit(files['inside.py'],
        ('hd.bind(c,a) for c,a in zip(self.caps,live.choices,strict=True)',
         'hd.bind(live.sw.bind(c,row),a) for c,a,row in zip(self.caps,live.choices,live.lastrows,strict=True)'),
        ('        live.prove(l,model)','        live.delay(l,model)'))
    files['trace.py']=edit(files['trace.py'],
        ('    x=store.tensor("token_embd.weight")[0][ids].long()', '''    assert (p.NX,p.MF,p.KF,p.epsF)==(5,43,32,53687)
    emb=store.tensor("token_embd.weight")[0]
    x=emb[ids].long()
    worker.live.enroll(emb,a)
    del emb'''),
        ('        model.attention_pass(layer,x,seq)','''        model.entered=x.clone()
        model.exited=x
        assert model.entered.is_contiguous() and x.is_contiguous()
        model.attention_pass(layer,x,seq)'''),
        ('    assert pred==tokens','''    assert pred==tokens
    worker.live.disclose(x)
    for s,last_y in enumerate(last):assert worker.live.sw.final(worker.live.lastrows[s])==last_y.tolist()'''))
    files['early.py']=edit(files['early.py'],
        ('            cap=decision.bind(cap,choice)','''            import live
            cap=decision.bind(live.sw.bind(cap,live.lastrows[s]),choice)'''))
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
