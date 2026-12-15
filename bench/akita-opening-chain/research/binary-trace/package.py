"""Construct I0256 from the complete overlapping 48-layer control."""
from pathlib import Path
import hashlib,io,sys,tarfile
here=Path(__file__).resolve().parent
catalog='b31f7fcef407cf6f3081ec225d950c170bbba4915d6ccb2da5fba3a056045367'
def edit(raw,*pairs):
    t=raw.decode()
    for old,new in pairs:
        assert old in t,old
        t=t.replace(old,new)
    compile(t,'worker','exec')
    return t.encode()
def queries(raw):
    return edit(raw,
        ('I0254','I0256'),('24,194,4','24,200,4'),('trace-slot-129','trace-slot-133'),
        ('22e5a2033eb73224194b45fb1158b68ec44795c7ce2fa2cad3155111e0b65cc7',catalog),
        ('import early as e','import early as e, binary as bt'),
        ('st,poles=original(l,s,h,bits)','st,poles=original(l,s,bytes(32),bits)'),
        ('z=vals[129:]','z=vals[133:]'),('s*129','s*133'),('i<129','i<133'),('128+i-129','128+i-133'),
        ('136','140'),
        ('corr,first,q,inputs):','corr,first,q,inputs,tc):'),
        ('m.capitem(cap,ZERO)','m.capitem(bt.link(cap,tc),ZERO)'),
        ('    def rows(st,value,count,degree):','''    rnd=bt.toss(st)
    goal,ctrl=bt.factors(l,tc,rnd)
    v=add(v,goal)
    def rows(st,value,count,degree):'''),
        ("    assert v==terminal(l,p,first,q,u,t,a,vals),'trace'",'''    local=terminal(l,p,first,q,u,t,a,vals)
    assert v==add(local,bt.terminal(tc,rnd,u,t,ctrl,vals[129:133])),'trace including counts'\n'''))
def driver(raw):
    return edit(raw,('import dense as d, fixed','import binary as bt,walk\nimport dense as d, fixed'),
        ('136','140'),('37*','41*'),('L*14*1024','L*21*1024'),
        ('    del model.silu','''    del model.silu
    encoded=sync()
    walk.fill(l,model,w)'''),
        ('encode_s=made-start','encode_s=encoded-start,histogram_s=made-encoded'),
        ('    initial=[m.capitem(c,ZERO) for c in model.caps]','''    tables=walk.prove(l,model,w)
    built=sync()
    initial=[m.capitem(bt.link(c,tc),ZERO) for c,tc in zip(model.caps,tables,strict=True)]'''),
        ('    coeff=gpu(ctrl)','''    rnd=bt.toss(st)
    count,extra=zip(*(bt.factors(l,tc,rnd) for tc in tables))
    claims=[add(a,b) for a,b in zip(claims,count,strict=True)]
    coeff=gpu([a+b for a,b in zip(ctrl,extra,strict=True)])
    vec=gpu([sum((eq(x) for x in bt.public(tc,rnd)),[]) for tc in tables])'''),
        ('time_vectors,routed,tab)','time_vectors,routed,vec,tab)'),
        ('equation_s=begin-start','table_s=built-start,equation_s=begin-built'))
def package(prior,work):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/overlap-trace/inputs.sha256').read_bytes()
    files={}
    for row in manifest.decode().splitlines():
        h,name=row.split()
        files[name]=(prior/name).read_bytes()
        assert hashlib.sha256(files[name]).hexdigest()==h
    assert files['layers.bin']==bytes(range(48))
    files['model.ptx']=(work/'model.ptx').read_bytes()
    files['pool']=(work/'linux/pool').read_bytes()
    files['trace.akita']=(work/'local/trace.akita').read_bytes()
    assert hashlib.sha256(files['trace.akita']).hexdigest()==catalog
    for name in ('binary.py','walk.py'):files[name]=(here/name).read_bytes()
    files['queries.py']=queries(files['queries.py'])
    files['live.py']=driver(files['live.py'])
    files['dense.py']=edit(files['dense.py'],('partsT".split()','partsT storeC buildC roundC foldC".split()'))
    files['worker.py']=edit(files['worker.py'],
        ('    host=bins.cpu().numpy()','''    assert torch.equal(bins,model.pre[offset:offset+L])
    host=bins.cpu().numpy()'''),
        ('    return old,shifts,claims,state','''    assert len(model.slots)==offset
    model.slots.extend((state[i],tuple(top[2*i:2*i+2]),poles[i]) for i in range(L))
    return old,shifts,claims,state'''))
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
