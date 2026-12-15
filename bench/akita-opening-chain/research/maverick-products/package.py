"""Freeze the public input tree and adapt the tested I0233 code to the I0234 loader."""
import hashlib,io,sys,tarfile
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
base=here.parents[1]/"results"
ma=here.parent/"model-opening"
sr=here.parent/"single-root"
prior,routes,work=map(Path,sys.argv[1:])
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def cut(s,a,b,c):
    i=s.index(a)
    return s[:i]+c+s[s.index(b,i):]
with tarfile.open(routes/"bundle.tar") as ar:
    files={m.name:ar.extractfile(m).read() for m in ar if m.isfile() and m.name not in ("inputs.sha256","h100.py")}
for line in (routes/"inputs.sha256").read_text().splitlines():
    h,n=line.split()
    if n!="h100.py":assert hashlib.sha256(files[n]).hexdigest()==h
for name in ("check.py","model.akita","heights.bin"):
    files[name]=(prior/name).read_bytes()
for name in ("h100.py","source.py","boundary.py","trace.py","receive.py","transfer.py","restore.py","NOTICE"):
    files[name]=(here/name).read_bytes()
for name in ("cache.py","registration.py"):
    files[name]=(here.parent/"volume"/name).read_bytes()
files["wsums.txt"]=(base/"maverick-products/calibration/wsums.txt").read_bytes()
files["ranges.txt"]=(work/"ranges.txt").read_bytes()
if (work/"reuse.json").is_file():files["reuse.json"]=(work/"reuse.json").read_bytes()
files["pieces.csv"]=(base/"single-root/pieces.csv").read_bytes()
files["routes.sha256"]=hashlib.sha256(np.load(base/"maverick-routes/h100/routes.npy",allow_pickle=False).tobytes()).hexdigest().encode()
files["model.ptx"]=(work/"model.ptx").read_bytes()
files["opening"]=(work/"cpu/opening").read_bytes()

s=(prior/"dense.py").read_text()
s=replace(s,'finish_image".split()', 'finish_image measure embedding matrix physical capture collapse".split()')
s=replace(s,'0,None,pointers,None','0,ptr(torch.cuda.current_stream().cuda_stream),pointers,None')
s=cut(s,'def check_response(','def products(','')
s=cut(s,'def clients(','def trial(','')
s=replace(s,'    pks=clients(t)','    pks=[gpu_e(ref.tags(t))]')
s=replace(s,'    launch("local_inputs",N//256,C*L,one,*pks[1:])','')
s=replace(s,'# Independent input witnesses use exact low and high equality products.','# Sample one independent column per model polynomial.')
s=replace(s,'return record,e,samples,','return record,e,samples,terminal,')
files["dense.py"]=s.encode()

s=(ma/"h100.py").read_text().split('def prove(')[0].replace('import verify','import boundary as verify')
s=replace(s,'    for i in range(M):','''    direct=torch.empty((8,1<<25),device="cuda",dtype=torch.int16)
    cases=[(0,0),(0,31),(159,10),(271,13),(360,5),(371,31),(372,10),(372,31)]
    for i in range(M):''')
s=replace(s,'        d.generate(w,i)','''        d.generate(w,i)
        for slot,(poly,block) in enumerate(cases):
            if poly==i:direct[slot].copy_(w.view(32,-1)[block])''')
s='import registration\n'+s
s=replace(s,'    key=upload(rx(2*P*D*8),"<i8")','''    key_bytes=rx(2*P*D*8)
    key_hash=registration.sha(key_bytes)
    key=upload(key_bytes,"<i8")
    del key_bytes''')
s=replace(s,'    tx(memoryview(result.cpu().numpy()).cast("B"))','''    residues=memoryview(result.cpu().numpy()).cast("B")
    sample=memoryview(direct.cpu().numpy()).cast("B")
    tx(residues,sample)''')
s=replace(s,'    save("registration.json",dict(','''    write_s=registration.save(key_hash,pin,residues,sample)
    save("registration.json",dict(reused=False,write_s=write_s,direct_bytes=direct.nbytes,''')
files["fixed.py"]=s.encode()

for name,x in files.items():
    if name.endswith(".py"):compile(x,name,"exec")
manifest="".join(hashlib.sha256(x).hexdigest()+"  "+n+"\n" for n,x in files.items()).encode()
files["inputs.sha256"]=manifest
(work/"inputs.sha256").write_bytes(manifest)
with tarfile.open(work/"bundle.tar","w:xz",preset=3) as ar:
    for n,x in files.items():
        f=tarfile.TarInfo(n)
        f.mode=0o755 if n=="opening" else 0o644
        f.size=len(x)
        ar.addfile(f,io.BytesIO(x))
data=(work/"bundle.tar").read_bytes()
print("packed",len(files),len(data),hashlib.sha256(data).hexdigest())
