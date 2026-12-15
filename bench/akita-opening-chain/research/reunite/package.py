"""Build one pinned device archive. Reuse the registration and column engine."""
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
def package(old,prior,target):
    files=archive(prior,'low-products')
    h=archive(old,'shift-opening')['h100.py'].decode()
    files['model.ptx']=(target/'model.ptx').read_bytes()
    for name in ('merge.py','reunite.py'):files[name]=(here/name).read_bytes()
    files['dense.py']=replace(files['dense.py'].decode(),('directWord".split()',
        'directWord packZ makeKeys correctZ localZ busMsg busFold rowZ retainZ inputZ headZ expandZ weightZ".split()')).encode()
    files['trace.py']=replace(files['trace.py'].decode(),('import worker','import reunite as worker'),
        ('model.words.fill_(-1)','model.raw.zero_()')).encode()
    w=files['worker.py'].decode()
    w=w[:w.index('class Capture')]+w[w.index('def prove('):]
    w=replace(w,('L=24','L=12'),('prove(l,model)','prove(l,model,offset)'),
         ('if a==l:', 'if a==l and offset<=s<offset+L:'),('host[s,:-1]','host[s-offset,:-1]'),
         ('low.begin(l,i,h,20)','low.begin(l,i+offset,h,20)'),('stats=dict(layer=l','stats=dict(offset=offset,layer=l'))
    files['worker.py']=(w+'    return old,shifts,claims,state\n').encode()
    h=h[:h.index('            expected=sweep.before')]+"""            import reunite
            reunite.pin=pin
            store.stage="inference"
            v,anchor=trace.capture(store)
"""+h[h.index('            save("capture.json"'):]
    h=replace(h,('audit=joint.audit(out)',"""import merge
    assert hashlib.sha256((out/'transcripts.bin').read_bytes()).hexdigest()=='0fbb623fdc07916c189083a9987cd5527067e76f508129ae8fcf4b01b0d01814'
    sizes=[]
    for i,(packet,side) in enumerate(merge.build(out)):
        assert merge.parse(pin,i,packet,side)==(stmt,proof)
        sizes.append(len(packet))
    assert len(sizes)==24
    audit=dict(sizes=sizes,trusted=len(side),statement=stmt[:32].hex(),occurrence_match=True)"""))
    files['h100.py']=h.encode()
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
