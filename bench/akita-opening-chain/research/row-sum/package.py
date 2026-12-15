"""Specialize the replay worker to stop after seven row coins."""
from pathlib import Path
import hashlib,io,sys,tarfile

here=Path(__file__).resolve().parent
baseline=here.parent/'shift-opening'
def swap(s,*edits):
    for a,b in edits:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s

def protocol(source):
    # Share the prefix with I0246, including the first seven challenges.
    # Change the domain at the first divergent message.
    return swap(source,
        ('return mul(r.dot(a,r.eq(point[:7])),r.dot(b,r.eq(point[7:])))','return r.dot(a,r.eq(point))'),
        ('u,v=r.eq(point[:7]),r.eq(point[7:])','u=r.eq(point)'),
        ('out=ZERO','out=[]'),
        ('out=add(out,mul(mul(v[t],b[t]),(x%P,y%P)))','out.append(mul(b[t],(x%P,y%P)))'),
        (r"return H(b'\x03'+origin+state)","return H(b'I0247/rows7/v1'+origin+state)"),
        ('len(point)==17','len(point)==7'),('r.little([alpha,beta])','r.little([alpha])+H(r.little(beta))'),
        ('if first:return ONE\n    if name in (\'Wq\',\'Wk\'):return beta if p.layers[l].rp else scale(alpha,4096)\n    return alpha',
         'assert first\n    return ONE'),
        ('return point[7:]','return None'),
        ('37*32+39*step','27*32+29*step'),('range(17)','range(7)'),
        ("len(pre['rounds'])==17","len(pre['rounds'])==7"),('step+17*(step+32)','step+7*(step+32)'))

def package(src,target):
    files={}
    assert (src/'inputs.sha256').read_bytes()==(here.parent.parent/'results/shift-opening/h100/inputs.sha256').read_bytes()
    for line in (src/'inputs.sha256').read_text().splitlines():
        sha,name=line.split()
        raw=(src/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        files[name]=raw
    files['joint.py']=protocol(files['joint.py'].decode()).encode()
    files['model.ptx']=(target/'model.ptx').read_bytes()
    files['projections.py']=(here/'projections.py').read_bytes()
    files['dense.py']=swap(files['dense.py'].decode(),('messages17".split()', 'messages17 scaleDirect lateInput".split()')).encode()
    text=files['sweep.py'].decode().split('    terminal=d.elems(')[0]
    files['sweep.py']=(swap(text,('import fixed','import fixed,projections'),
        ('self.taps={}','self.kept=projections.Inputs(store.p,trace.plan(store))\n        self.taps={}'),
        ('self.output_count+=z.numel()','self.kept.tap(self,x,z,name,l,e)\n        self.output_count+=z.numel()'),
        ('return [[terms','return self.kept,[[terms'),('a,inputs=trace.capture','a,(kept,inputs)=trace.capture'),
        ('range(17)','range(7)'))+(here/'terminal.inc').read_text()).encode()
    s=files['h100.py'].decode()
    files['h100.py']=(s[:s.index('            expected=sweep.before')]+
        '            v,anchor=sweep.before(store,pin)\n'+s[s.index('            save("capture.json"'):]).encode()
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
