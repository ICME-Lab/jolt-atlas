"""Build from a checked, unpacked I0240 replay worker, without any new source download."""
from pathlib import Path
import tarfile,io,hashlib,sys
before,out=map(Path,sys.argv[1:])
here=Path(__file__).resolve().parent
files={}
for entry in (before/'inputs.sha256').read_text().splitlines():
    sha,name=entry.split()
    raw=(before/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    files[name]=raw
assert 'reuse.json' in files
def change(name,items):
    text=files[name].decode()
    for a,b in items:
        assert text.count(a)==1,a
        text=text.replace(a,b)
    files[name]=text.encode()
change('dense.py',[('capture collapse".split()', 'capture collapse collect17 spread17 messages17".split()')])
change('trace.py',[
    ('import dense as d','import dense as d\nimport joint'),
    ('r.domain(0)+b"layer"','joint.origin+b"layer"'),
    ('route=r.tags(0)','route=joint.tags0(joint.origin)'),
    ('r.domain(0)+b"dest/"','joint.origin+b"dest/"'),
    ('tags=[r.mul(layer,t) for t in a]+[layer]',
     'factor=r.mul(layer,joint.factor(store.p,name,l))\n        tags=[r.mul(factor,t) for t in a]+[layer]'),
    ('r.eq(rowpoint())','r.eq(joint.old.rowpoint())'),
    ('r.eq(r.elements(r.domain(0)+b"time",10))','r.eq(timepoint)'),
    ('anchors=collapse(model.claims,L,202048)','anchors=model.finish() if joint.first else collapse(model.claims,L,202048)')])
change('h100.py',[
    ('import trace,transfer,registration','import trace,transfer,registration,sweep,joint'),
    ('audit=verifier.audit(out)','audit=joint.audit(out)'),
    ('    store=Store(Parameters.read','    assert Path("reuse.json").is_file()\n    store=Store(Parameters.read'),
    ('            store.stage="inference"', '''            expected=sweep.before(store,pin)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            store.stage="inference"'''),
    ('            v,anchor=trace.capture(store)','''            v,anchor=trace.capture(store)
            assert expected==anchor,("shift disagreement",sum(a!=b for a,b in zip(expected,anchor)))
            log("all 24 transitions verified")''')])
for name in ['joint.py','sweep.py']:files[name]=(here/name).read_bytes()
files['model.ptx']=(out/'model.ptx').read_bytes()
for name,raw in files.items():
    if name.endswith('.py'):compile(raw,name,'exec')
manifest=''.join(hashlib.sha256(x).hexdigest()+'  '+k+'\n' for k,x in files.items()).encode()
(out/'inputs.sha256').write_bytes(manifest)
files['inputs.sha256']=manifest
with tarfile.open(out/'bundle.tar','w:xz',preset=3) as ar:
    for name,raw in files.items():
        f=tarfile.TarInfo(name)
        f.mode=0o755 if name=='opening' else 0o644
        f.size=len(raw)
        ar.addfile(f,io.BytesIO(raw))
print('archive',len(files),hashlib.sha256((out/'bundle.tar').read_bytes()).hexdigest())
