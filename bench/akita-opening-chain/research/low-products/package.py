"""Package the occurrence test against the audited 24-slot trace fixture."""
from pathlib import Path
import hashlib,io,sys,tarfile

here=Path(__file__).resolve().parent
def swap(s,*edits):
    for a,b in edits:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s

def package(src,target):
    files={}
    assert (src/'inputs.sha256').read_bytes()==(here.parent.parent/'results/shift-opening/h100/inputs.sha256').read_bytes()
    for line in (src/'inputs.sha256').read_text().splitlines():
        sha,name=line.split()
        raw=(src/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        files[name]=raw
    files['model.ptx']=(target/'model.ptx').read_bytes()
    files['layout.csv']=(here.parent.parent/'results/late-scale/layout.csv').read_bytes()
    for name in ('low.py','worker.py'):files[name]=(here/name).read_bytes()
    files['dense.py']=swap(files['dense.py'].decode(),('messages17".split()',
        'messages17 collectWords histogram countRoots products suffix proveRound reduceRound directWord".split()')).encode()
    files['trace.py']=swap(files['trace.py'].decode(),
        ('model=Trace(store)','import worker\n    model=worker.Capture(store)'),
        ('        store.load(layer)','        model.words.fill_(-1)\n        store.load(layer)'),
        ('        if layer%4==3:', '        store.bank.clear()\n        torch.cuda.empty_cache()\n        worker.prove(layer,model)\n        if layer%4==3:'),
        ('anchors=model.finish() if joint.first else collapse(model.claims,L,202048)','anchors=model.finish()')).encode()
    s=files['h100.py'].decode()
    files['h100.py']=(s[:s.index('def independent_columns')]+s[s.index('if __name__=="__main__":'):
        s.index('    torch.cuda.reset_peak_memory_stats()')]+"""    torch.cuda.reset_peak_memory_stats()
    store.stage='low'
    start=clock()
    trace.capture(store)
    end=clock()
    save("traffic.json",store.reader.summary())
    store.reader.pool.shutdown()
    save("completed.json",dict(measured_s=end-start,worker_s=clock()-d.start,**memory()))
    log("low products completed",round(end-start,3))
""").encode()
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
