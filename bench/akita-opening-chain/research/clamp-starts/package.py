"""Assemble I0262 directly from the checked gate archive."""
from pathlib import Path
import hashlib,io,re,sys,tarfile
here=Path(__file__).resolve().parent
catalog='c2cdd0d256bb488d55bbc9ddd19bbc310ed55874960cc4c6baab055b2e21eee4'
def edit(raw,*edits):
    code=raw.decode()
    for a,b in edits:
        assert a in code,a
        code=code.replace(a,b)
    compile(code,'worker','exec')
    return code.encode()
def widen(raw):
    data=raw.decode()
    for a,b in [(267,291),(178,194),(185,201),(186,202),(187,203),(190,206)]:
        data=re.sub(r'\b'+str(a)+r'\b',str(b),data)
    return data.encode()
def queries(raw):
    return edit(widen(raw),('I0261','I0262'),
        ('a8091aee20c0ddd22fbbdeedb21f3bd1187100585f81008d03c6e0b7c1b1e757',catalog),
        ('    i,n,b=layout(c)','''    i,n,b=layout(c)
    if c<7:return add(scale(w[2*c],2048 if c<6 else 1),w[186+c])'''))
def router(raw):return widen(raw)
def capture(raw):
    return edit(raw,
        ('        def graph_call():','''        self.checkK=torch.empty((24,2,1024,7168),device=x.device,dtype=torch.int16)
        def record(name,l,z):
            if name in ('qw','kw','vw','q','k','v'):outputs[name]=z
        outputs={}
        def graph_call():'''),
        ('self._attention(layer,buf,seq,checks,_record_nothing)','self._attention(layer,buf,seq,checks,record)'),
        ('                for args in self.attention.values():self.tap(*args)','''                for side,tail in enumerate(('w','')):
                    for part,offset in (('q',0),('k',5120),('v',6144)):
                        z=outputs[part+tail]
                        self.checkK[j,side,:,offset:offset+z.shape[1]].copy_(z)
                for args in self.attention.values():self.tap(*args)'''))
def driver(raw):
    return edit(widen(raw),
        ('heightG=[1024,1024]*16+[1024,0]*16','heightG=[1024,1024]*30+[1024,0]*2'),
        ("    d.launch('sealG',16*4096,L,w,rawG,flag)", """    d.launch('sealG',16*4096,L,w,rawG,flag)
    d.launch('checkK',7*4096,L,w,model.checkK,rawG,flag)
    del model.checkK"""),
        ('gate layout or reference','gate or QKV layout or reference'),
        ('sites=L*gt.MASS','qkv=L*7*N,sites=L*gt.MASS'),
        ("    d.log('gate checked'", "    d.log('signed and clamped QKV checked',l,L*7*N)\n    d.log('gate checked'"))
def package(prior,work):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/gate-intervals/inputs.sha256').read_bytes()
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
    files['dense.py']=edit(files['dense.py'],('sealG keysG','sealG checkK keysG'))
    files['walk.py']=widen(files['walk.py'])
    files['reunite.py']=widen(files['reunite.py'])
    files['worker.py']=edit(files['worker.py'],('mul(delta,sub(ONE,old[s][24]))','mul(delta,gt.active(old[s]))'))
    files['trace.py']=capture(files['trace.py'])
    for name in ['trace.py','reunite.py']:
        files[name]=edit(files[name],('16384*1024),dtype=torch.int64','16384*1024),dtype=torch.int32'))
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
