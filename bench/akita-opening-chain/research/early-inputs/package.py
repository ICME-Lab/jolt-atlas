"""Bind the new run to the exact live source and verified column driver."""
from pathlib import Path
import hashlib,io,sys,tarfile
here=Path(__file__).resolve().parent
def replace(text,*edits):
    for a,b in edits:
        assert text.count(a)==1,a
        text=text.replace(a,b)
    return text
def archive(src,kind):
    assert (src/'inputs.sha256').read_bytes()==(here.parent.parent/'results'/kind/'h100/inputs.sha256').read_bytes()
    data={}
    for line in (src/'inputs.sha256').read_text().splitlines():
        sha,name=line.split()
        raw=(src/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        data[name]=raw
    return data
def package(prior,target):
    files=archive(prior,'reunite')
    files['model.ptx']=(target/'model.ptx').read_bytes()
    for name in ('early.py','inside.py'):files[name]=(here/name).read_bytes()
    files['dense.py']=replace(files['dense.py'].decode(),('weightZ".split()',
        'weightZ projectA mixA localA rawHeadA initHeadA expandA projectB finishB retainB restoreB".split()')).encode()
    files['trace.py']=replace(files['trace.py'].decode(),('import reunite as worker','import inside as worker'),
        ('        store.bank.clear()\n        torch.cuda.empty_cache()','        torch.cuda.empty_cache()')).encode()
    files['worker.py']=replace(files['worker.py'].decode(),('L=12','L=8')).encode()
    text=files['reunite.py'].decode()
    text=text[:text.index('    def head(')]+text[text.index('def bus('):]
    text=text[:text.index('def project(')]+text[text.index('def prove('):]
    text=replace(text,('self.v=d.alloc(L*52*N).zero_()','self.v=None'),
        ('torch.empty(12<<26','torch.empty(8<<26'),('in (0,12):','in (0,8,16):'),('1<<18,12','1<<18,8'),
        ('project(model,l,end,gpu(role),mode)','model.local(l,end,role)'))
    files['reunite.py']=text.encode()
    files['h100.py']=replace(files['h100.py'].decode(),('    import merge','    import early as merge'),
        ('        assert merge.parse(pin,i,packet,side)==(stmt,proof)',
         '        pair,late=merge.parse(pin,i,packet,side,return_inputs=True)\n        assert pair==(stmt,proof) and late==direct[i*C:(i+1)*C]')).encode()
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    manifest=''.join(hashlib.sha256(x).hexdigest()+'  '+k+'\n' for k,x in files.items()).encode()
    (target/'inputs.sha256').write_bytes(manifest)
    files['inputs.sha256']=manifest
    with tarfile.open(target/'bundle.tar','w:xz',preset=3) as ar:
        for name,raw in files.items():
            f=tarfile.TarInfo(name)
            f.mode=0o755 if name=='opening' else 0o644
            f.size=len(raw)
            ar.addfile(f,io.BytesIO(raw))
    print('archive',len(files),hashlib.sha256((target/'bundle.tar').read_bytes()).hexdigest())

if __name__=='__main__':package(*map(Path,sys.argv[1:]))
