"""Recreate the pinned early-input worker and add the trace protocol."""
from pathlib import Path
import io,tarfile,sys,hashlib
here=Path(__file__).resolve().parent
def replace(data,*edits):
    t=data.decode()
    for x,y in edits:
        assert t.count(x)==1,x
        t=t.replace(x,y)
    return t.encode()
def package(prior,work,layers):
    manifest=(prior/'inputs.sha256').read_bytes()
    assert manifest==(here.parents[1]/'results/early-inputs/h100/inputs.sha256').read_bytes()
    files={}
    for row in manifest.decode().splitlines():
        h,name=row.split()
        files[name]=(prior/name).read_bytes()
        assert hashlib.sha256(files[name]).hexdigest()==h
    files['pool']=(work/'linux/pool').read_bytes()
    files['trace.akita']=(work/'local/trace.akita').read_bytes()
    files['layers.bin']=bytes(layers)
    files['model.ptx']=(work/'model.ptx').read_bytes()
    for name in ('live.py','queries.py'):files[name]=(here/name).read_bytes()
    extra='keyT tilesT imageT responseT sealT factorsT prepareT pubT mixT contractT evalT stackT partsT'
    files['dense.py']=replace(files['dense.py'],('restoreB".split()',f'restoreB {extra}".split()'))
    files['inside.py']=replace(files['inside.py'],('import time','import time,live'),
        ('        self.saved=[]','        self.saved=[]\n        live.prepare(z.pin)'),
        ('    def head(self,x,output):','''    def note(self,name,l,value):
        live.note(self,name,l,value)
        return super().note(name,l,value)
    def head(self,x,output):'''),
        ('        del data,last','        if l in live.layers:self.ended=(t,q,x)\n        del data,last'),
        ('    z.prove(l,model)\n    model.weights.bank.clear()','''    if l in live.layers:live.seal(l,model)
    z.prove(l,model)
    model.weights.bank.clear()
    if l in live.layers:
        torch.cuda.empty_cache()
        live.prove(l,model)'''))
    files['reunite.py']=replace(files['reunite.py'],
        ('    model.local(l,end,role)','    model.incoming=(points,shifts,corr)\n    model.local(l,end,role)'))
    old=next(a for a in files['h100.py'].decode().splitlines() if 'transcripts.bin' in a)
    files['h100.py']=replace(files['h100.py'],(old,'''    import queries,live
    assert [v['layer'] for v in live.stats]==live.layers
    transcripts=(out/'transcripts.bin').read_bytes()
    assert len(transcripts)==48*24*merge.m.RECORD
    checks=[(out/f'trace-{l}.bin').read_bytes() for l in live.layers]
    assert all(b[:256]==live.registry[l] for b,l in zip(checks,live.layers,strict=True))
    assert all(len(b)==queries.record_bytes()+v['proof'] for b,v in zip(checks,live.stats,strict=True))'''),
        ('occurrence_match=True','occurrence_sha=hashlib.sha256(transcripts).hexdigest()'))
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    manifest=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in files.items()).encode()
    files['inputs.sha256']=manifest
    (work/'inputs.sha256').write_bytes(manifest)
    with tarfile.open(work/'bundle.tar','w:xz',preset=3) as ar:
        for name,raw in files.items():
            f=tarfile.TarInfo(name)
            f.mode=0o755 if name in ('pool','opening') else 0o644
            f.size=len(raw)
            ar.addfile(f,io.BytesIO(raw))
    print('archive',len(files),len(layers),hashlib.sha256((work/'bundle.tar').read_bytes()).hexdigest())

if __name__=='__main__':
    assert sys.argv[3] in ('three','all')
    package(Path(sys.argv[1]),Path(sys.argv[2]),[0,1,3] if sys.argv[3]=='three' else range(48))
