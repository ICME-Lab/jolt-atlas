"""Assemble I0261 from the pinned state-link worker with one extra product argument."""
from pathlib import Path
import hashlib,io,re,sys,tarfile
here=Path(__file__).resolve().parent
catalog='a8091aee20c0ddd22fbbdeedb21f3bd1187100585f81008d03c6e0b7c1b1e757'
def edit(raw,*edits):
    code=raw.decode()
    for a,b in edits:
        assert a in code,a
        code=code.replace(a,b)
    compile(code,'worker','exec')
    return code.encode()
def queries(raw):
    return edit(raw,('I0259','I0261'),('24,237,4','24,267,4'),
        ('158','178'),('165','185'),('170','190'),
        ('be18eecfeb32ec2e4bc277e23cae1e9a3607ebfbc4d7c95590339a04189a0a31',catalog),
        ('state as sw','state as sw, gate as gt'),('tc,head,pair):','tc,head,pair,gates):'),
        ('    i,n,b=layout(c)','''    i,n,b=layout(c)
    if 12<=c<28:
        return sub(add(w[i],mul(w[i+1],add((65536,0),w[158+c-12]))),(128,0))'''),
        ('w=vals[:129]','w=vals[:178]'),
        ('m.capitem(sw.link(bt.link(cap,tc),pair),ZERO)',
         'm.capitem(gt.link(sw.link(bt.link(cap,tc),pair),gates),ZERO)'),
        ('    weights=sw.weights(st,pair)','''    weights=sw.weights(st,pair)
    root=scope(base,l,reg)
    coeffG=gt.weights(st,root,gates)
    v=add(v,coeffG[0])'''),
        ('    local=add(local,sw.terminal(st0,pair,u,t,vals))',
         '''    local=add(local,sw.terminal(st0,pair,u,t,vals))
    local=add(local,gt.terminal(root,coeffG,u,t,vals))'''))
def router(raw):
    return edit(raw,('vals[158:165]','vals[178:185]'),('vals[165]','vals[185]'),
        ('vals[166]','vals[186]'),('vals[167:170]','vals[187:190]'))
def positioned(code,names):
    for op,new in names:
        code,n=re.subn(r"d.launch\('"+op+r"',(.+?),(L),",r"d.launch('"+new+r"',\1,\2,entries,",code)
        assert n,op
    return code
def occurrence(raw):
    code=raw.decode()
    option=code[code.index('def prove('):]
    begin=option.index('    with (d.result/')
    option=option[:begin]+"""    assert len(model.gslots)==offset
    model.gslots.extend((state[i],tuple(top[2*i:2*i+2]),poles[i]) for i in range(L))
    return list(zip(old,shifts,claims,map(bytes,tapes),strict=True))
"""
    option=positioned(option,[('countRoots','rootsG'),('products','productsG'),('proveRound','proveG'),
        ('reduceRound','reduceG'),('directWord','directG')])
    option=edit(option.encode(),('def prove(l,model,offset):','def proveG(l,model,offset,scope,entries,heightG):'),
        ('    roles=low.roles[l]','    import gate as gt'),
        ('router.heights(l)','heightG'),('model.pre[','model.gpre['),('low.mass(l)','gt.MASS'),
        ("f'counts-{l}-{s}.bin'","f'gate-counts-{l}-{s}.bin'"),
        ('low.begin(l,i+offset,h,20)','gt.begin(scope,i+offset)'),
        ('factor=low.factor(l)','factor=(1,1)'),
        ('inverse=[pow(1<<row[4],-1,P) for row in roles]','inverse=[1]*64'),
        ('low.active(l,old[s],20)','sub(ONE,old[s][24])'))
    return raw+b'\n'+option
def walk(raw):
    s=raw.decode()
    extra=s[s.index('def prove('):s.index("    with (d.result/'tables.bin'")]
    extra=positioned(extra,[('buildC','buildG'),('roundC','roundG'),('foldC','foldG')])
    extra=edit(extra.encode(),('def prove(l,model,w):','def gcount(l,model,w,entries):'),
        ('model.pre','model.gpre'),('model.slots','model.gslots'))
    return edit(raw,('158*s','178*s'))+b'\n'+extra+b'    return [bt.end(*row) for row in zip(states,old,poles,claims,strict=True)],tapes\n'
def driver(raw):
    code=edit(raw,('170','190'),('44*N','81*N'),('44*size','81*size'),('26*1024','32*1024'),
        ("    d.launch('stateW'", "    gateSeal(l,model,w,flag)\n    d.launch('stateW'"),
        ('    walk.fill(l,model,w)','    walk.fill(l,model,w)\n    gateCounts(l,model,w)'),
        ('    cur=SimpleNamespace(sealed=model.sealed,','    cur=SimpleNamespace(gates=model.gates,gtable=model.gtable,sealed=model.sealed,'),
        ('    del model.sealed,model.incoming,','    del model.gates,model.gtable,model.sealed,model.incoming,'),
        ('m.capitem(sw.link(bt.link(c,tc),a),ZERO) for c,tc,a in zip(model.caps,tables,pair,strict=True)',
         'm.capitem(gt.link(sw.link(bt.link(c,tc),a),g),ZERO) for c,tc,a,g in zip(model.caps,tables,pair,model.gates,strict=True)'),
        ('    coeff=gpu([a+b+y[1]+z0[1] for a,b,y,z0 in zip(ctrl,extra,routers,links,strict=True)])',
         '''    typed=[gt.weights(st,q.scope(base,l,registry[l]),g) for g in model.gates]
    claims=[add(c,z0[0]) for c,z0 in zip(claims,typed,strict=True)]
    coeff=gpu([a+b+y[1]+z0[1]+g[1] for a,b,y,z0,g in zip(ctrl,extra,routers,links,typed,strict=True)])'''),
        ('+z0[2] for tc,y,z0 in zip(tables,routers,links,strict=True)',
         '+z0[2]+sum((eq(v0) for v0 in g[2]),[]) for tc,y,z0,g in zip(tables,routers,links,typed,strict=True)'),
        ('30*L*N','13*L*N'),('30*size','13*size'),
        ("        d.launch('setupD',4096,L,w,vector,gpu([line[2] for line in decision]),left)",
         """        binaryD=gpu([line[2] for line in decision])
        d.launch('setupD',4096,L,w,vector,binaryD,left)"""),
        ("d.launch('evalD',chunks,L*degree,left,size","d.launch('evalD',chunks,L*degree,left,binaryD,size"),
        ("d.launch('evalD',1,L*degree,None,size","d.launch('evalD',1,L*degree,None,None,size"),
        ('    folded=sync()','    torch.cuda.empty_cache()\n    folded=sync()'),
        ('    mask=ONE','''    mask=ONE
    publicG=entries.repeat((8,1))
    otherG=d.alloc(N//2)'''),
        ('decision,routers):','decision,routers,entries):'),
        ("d.launch('mixT',chunks,L*degree,a,","d.launch('mixT',chunks,L*degree,publicG,a,"),
        ("d.launch('mixT',1,L*degree,None,","d.launch('mixT',1,L*degree,None,None,"),
        ("        d.launch('pubT'", """        d.launch('busFold',(size//2+255)//256,1,publicG,size//2,xs,otherG)
        publicG,otherG=otherG,publicG
        d.launch('pubT'"""),
        ('    u,t,st,rounds=reduce(w,coeff,tab,claims,st,routed,extra,routers)',
         '    u,t,st,rounds=reduce(w,coeff,tab,claims,st,routed,extra,routers,model.gtable)'))
    return code+b'\n'+(here/'device.py').read_bytes()
def package(prior,work):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/state-link/inputs.sha256').read_bytes()
    files={}
    for row in manifest.decode().splitlines():
        h,name=row.split()
        files[name]=(prior/name).read_bytes()
        assert hashlib.sha256(files[name]).hexdigest()==h
    files['pool']=(work/'linux/pool').read_bytes()
    files['model.ptx']=(work/'model.ptx').read_bytes()
    files['trace.akita']=(work/'local/trace.akita').read_bytes()
    assert hashlib.sha256(files['trace.akita']).hexdigest()==catalog
    files['gate.py']=(here/'gate.py').read_bytes()
    files['queries.py']=queries(files['queries.py'])
    files['router.py']=router(files['router.py'])
    files['live.py']=driver(files['live.py'])
    files['dense.py']=edit(files['dense.py'],
        ('valuesW".split()', 'valuesW tableG sealG keysG rootsG productsG proveG reduceG directG storeG buildG roundG foldG".split()'))
    files['walk.py']=walk(files['walk.py'])
    files['worker.py']=occurrence(files['worker.py'])
    files['reunite.py']=edit(files['reunite.py'],('158*offset','178*offset'))
    files['inside.py']=edit(files['inside.py'],
        ('        del self.raw,self.compact,self.wide','        assert not hasattr(self,"raw")'),
        ('        live.delay(l,model)','''        del model.raw,model.compact,model.wide
        live.gateProof(l,model)
        torch.cuda.empty_cache()
        live.delay(l,model)'''))
    files['trace.py']=edit(files['trace.py'],('        model.raw.zero_()\n        store.load(layer)', '''        torch.cuda.empty_cache()
        store.load(layer)
        if layer:
            model.raw=torch.empty((24,50<<20),dtype=torch.int64,device='cuda')
            model.compact=torch.empty((24,20480*1024),dtype=torch.int16,device='cuda')
            model.wide=torch.empty((24,16384*1024),dtype=torch.int64,device='cuda')
        model.raw.zero_()'''))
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
