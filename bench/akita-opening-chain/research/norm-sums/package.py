"""Assemble I0263 from the checked clamp archive."""
from pathlib import Path
import hashlib,io,re,sys,tarfile
here=Path(__file__).resolve().parent
catalog='06304815818c48ac01a8b48a8ae3ad85e59a378890a19f7d42012ee4dc7cad76'
def edit(raw,*edits):
    code=raw.decode()
    for a,b in edits:
        assert a in code,a
        code=code.replace(a,b)
    compile(code,'worker','exec')
    return code.encode()
def widen(raw):
    data=raw.decode()
    for a,b in [(291,342),(194,228),(201,235),(202,236),(203,237),(206,240)]:
        data=re.sub(r'\b'+str(a)+r'\b',str(b),data)
    return data.encode()
def queries(raw):
    return edit(widen(raw),('I0262','I0263'),('gate as gt','gate as gt, norms as nr'),
        ('c2cdd0d256bb488d55bbc9ddd19bbc310ed55874960cc4c6baab055b2e21eee4',catalog),
        ('    if 12<=c<28:', '    if 7<=c<12:return sub(nr.word(w,i),nr.word(w,143+3*(c-7)))\n    if 12<=c<28:'),
        ('head,pair,gates):','head,pair,gates,normarg):'),
        ('gt.link(sw.link(bt.link(cap,tc),pair),gates)','nr.link(gt.link(sw.link(bt.link(cap,tc),pair),gates),normarg)'),
        ('    v=add(v,coeffG[0])','''    assert normarg.layer==l
    coeffN=nr.weights(st,root,normarg)
    v=add(v,add(coeffG[0],coeffN[0]))'''),
        ('    local=add(local,gt.terminal', '    local=add(local,nr.terminal(root,coeffN,u,t,vals))\n    local=add(local,gt.terminal'))
def state(raw):
    start=raw.index(b'    x=[add(scale(w[145')
    end=raw.index(b'    y=[add(x[i]',start)
    return raw[:start]+b'    import norms as nr\n    x=[nr.word(w,143+3*i) for i in range(5)]\n'+raw[end:]
def gate(raw):
    return edit(raw,('MASS=62','MASS=63'),('I0262','I0263'),
        ('mul(mul(p[21],p[22]),mul(p[23],p[24]))','mul(p[20],mul(mul(p[21],p[22]),mul(p[23],p[24])))'),
        ('def verify(root,s,packet):','def verify(root,s,packet,start=begin,mask_fn=active):'),
        ('st,poles=begin(root,s)','st,poles=start(root,s)'),('mask=active(pt)','mask=mask_fn(pt)'),
        ('a[:62]','a[:63]'),('a[62:]','a[63:]'),('scale(a[61],4)','scale(a[61],4),scale(a[62],2)'),
        ('    return goal,ctrl,','    ctrl.append(scale(mul(v,mul(a[62],add(A,S))),-1))\n    return goal,ctrl,'),
        ('dot(a[93:],extra)','dot(a[93:],extra+[w[100]])'))
def capture(raw):
    return edit(raw,
        ('        self.checkK=torch.empty','''        self.normRc=torch.empty((24,2,1024),device=x.device,dtype=torch.int64)
        self.normW=torch.empty((24,2,1024,5120),device=x.device,dtype=torch.int16)
        self.checkK=torch.empty'''),
        ("'q','k','v'):outputs","'q','k','v','a_Rc','a_w'):outputs"),
        ('                for side,tail in',"""                self.normRc[j,0].copy_(outputs['a_Rc'])
                self.normW[j,0].copy_(outputs['a_w'])
                for side,tail in"""))
def worker(raw):
    i=raw.index(b'\ndef proveG')
    data=raw[i:]
    start=data.index(b'    heights=torch.tensor')
    end=data.index(b'    host=bins',start)
    g=data[:start]+b'    bins=model.gpre[offset:offset+L]\n'+data[end:]
    n=edit(g,('def proveG','def proveN'),('import gate','import norms'),('gate-counts-','norm-counts-'))
    return raw[:i]+g+n
def driver(raw):
    raw=edit(widen(raw),
        ('def note(model,name,l,value):',"""def note(model,name,l,value):
    if name in ('m_Rc','m_w'):
        sl=slice(model.start,model.start+model.batch)
        if name=='m_Rc':model.normRc[sl,1].copy_(value.view(-1,1024))
        else:model.normW[sl,1].copy_(value.view(-1,1024,5120))"""),
        ('    del model.entered,model.exited','    del model.entered,model.exited\n    normSeal(l,model,w,flag)'),
        ('    gateCounts(l,model,w)\n    made=sync()', '''    gateCounts(l,model,w)
    middle=sync()
    normCounts(l,model,w)
    made=sync()'''),
        ('histogram_s=made-encoded,','histogram_s=made-encoded,norm_histogram_s=made-middle,'),
        ('heightG=[1024,1024]*30+[1024,0]*2','heightG=[1024,1024]*31+[1024,0]'),
        ("d.launch('histogram',4096,8,tmp,bins[s:],h)","d.launch('histTyped',4096,8,tmp,bins[s:],63)"),
        ('cur=SimpleNamespace(gates=', 'cur=SimpleNamespace(normarg=model.normarg,normtable=model.normtable,gates='),
        ('del model.gates,model.gtable','del model.normarg,model.normtable,model.gates,model.gtable'),
        ('gt.link(sw.link(bt.link(c,tc),a),g),ZERO) for c,tc,a,g in zip(model.caps,tables,pair,model.gates,',
         'nr.link(gt.link(sw.link(bt.link(c,tc),a),g),n),ZERO) for c,tc,a,g,n in zip(model.caps,tables,pair,model.gates,model.normarg,'),
        ('    coeff=gpu([a+b+y[1]+z0[1]+g[1] for a,b,y,z0,g in zip(ctrl,extra,routers,links,typed,strict=True)])',
         '''    norms=[nr.weights(st,q.scope(base,l,registry[l]),g) for g in model.normarg]
    claims=[add(v,w0[0]) for v,w0 in zip(claims,norms,strict=True)]
    coeff=gpu([a+b+y[1]+z0[1]+g[1]+n[1] for a,b,y,z0,g,n in zip(ctrl,extra,routers,links,typed,norms,strict=True)])
    assert len(coeff)==L*372'''),
        ('for v0 in g[2]),[]) for tc,y,z0,g in zip(tables,routers,links,typed,strict=True)])',
         '''for v0 in g[2]+n[2]),[])+n[3]+n[4] for tc,y,z0,g,n in zip(tables,routers,links,typed,norms,strict=True)])
    assert len(vec)==L*26624'''),
        ('routers,model.gtable)','routers,model.gtable,model.normtable)'),
        ('routers,entries):','routers,entries,nexttable):'),
        ('    otherG=d.alloc(N//2)','    otherG=d.alloc(N//2)\n    publicN=nexttable.repeat((8,1))\n    otherN=d.alloc(N//2)'),
        ('L*32*1024','L*43*1024'),
        ('    a=d.alloc(L*81*N)','    torch.cuda.empty_cache()\n    a=d.alloc(L*109*N)'),
        ('    b=d.alloc(L*81*N//2)','    scratch=d.alloc(109*N//2)'),
        ('L*degree,publicG,a,tab','L*degree,publicG,publicN,a,tab'),
        ("d.launch('mixT',1,L*degree,None,None,None,None,n", "d.launch('mixT',1,L*degree,None,None,None,None,None,n"),
        ("        d.launch('busFold',(81*size//2+255)//256,L,a,81*size//2,xs,b)", """        n1=109*size//2
        if not step:
            d.launch('busFold',(n1+255)//256,1,a,n1,xs,scratch)
            for i,group in [(1,1),(2,2),(4,4),(8,8),(16,8)]:
                d.launch('busFold',(n1+255)//256,group,a[2*i*n1:],n1,xs[i:],a[i*n1:])
            a[:n1].copy_(scratch)
            del scratch
            b,a=a[:L*n1],a[L*n1:]
        else:d.launch('busFold',(n1+255)//256,L,a,n1,xs,b)
        d.launch('busFold',(size//2+255)//256,1,publicN,size//2,xs,otherN)
        publicN,otherN=otherN,publicN"""))
    return raw+b'\n'+(here/'device.py').read_bytes()
def package(prior,work):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/clamp-starts/inputs.sha256').read_bytes()
    files={}
    for row in manifest.decode().splitlines():
        h,name=row.split()
        files[name]=(prior/name).read_bytes()
        assert hashlib.sha256(files[name]).hexdigest()==h
    files['pool']=(work/'linux/pool').read_bytes()
    files['model.ptx']=(work/'model.ptx').read_bytes()
    files['trace.akita']=(work/'local/trace.akita').read_bytes()
    assert hashlib.sha256(files['trace.akita']).hexdigest()==catalog
    files['norms.py']=(here/'norms.py').read_bytes()
    for name,fn in [('gate',gate),('queries',queries),('state',state),('trace',capture),('router',widen),
                    ('live',driver),('worker',worker),('walk',widen)]:files[name+'.py']=fn(files[name+'.py'])
    files['inside.py']=edit(files['inside.py'],("        d.launch('retainZ',","        del self.raw\n        d.launch('retainZ',"),('del model.raw,model.compact','del model.compact'),('live.gateProof(l,model)','live.gateProof(l,model)\n        live.normProof(l,model)'))
    files['dense.py']=edit(files['dense.py'],('sealG checkK keysG','sealG checkK keysG encodeN keysN histTyped'))
    files['reunite.py']=edit(widen(files['reunite.py']),('worker.L=3 if l==47 else 4','worker.L=2 if l==47 else 3'))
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
