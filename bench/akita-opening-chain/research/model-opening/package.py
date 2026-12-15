"""Assemble only the public experiment, one Linux executable and the local PTX."""
from pathlib import Path
import hashlib,io,sys,tarfile
here=Path(__file__).resolve().parent
sr=here.parent/"single-root"
reference=here.parents[1]/"results/single-root"
work=Path(sys.argv[1])
inputs=Path(sys.argv[2])
h=(inputs/"heights.bin").read_bytes()
assert hashlib.sha256(h).hexdigest() in (reference/"inputs.sha256").read_text()
# Keep the measured first scan, message and partial path byte-for-byte until the diagnostic shifts.
s=(sr/"h100.py").read_text().split("    # Diagnostic challenges")[0]
s=s.replace('report2".split()', 'report2 key_transform weight_transform dot_tiles finish_image".split()')
s+='''    torch.cuda.synchronize()
    return record,e,samples,{name:sum(a.elapsed_time(b) for a,b in ev)/1000 for name,ev in events.items()}
'''
assert "dot_tiles" in s
files={"model.akita":(reference/"model.akita").read_bytes(),"heights.bin":h,
       "dense.py":s.encode(),"check.py":(sr/"check.py").read_bytes(),
       "model.ptx":(work/"model.ptx").read_bytes(),"opening":(work/"cpu/opening").read_bytes(),
       "verify.py":(here/"verify.py").read_bytes(),"h100.py":(here/"h100.py").read_bytes()}
for name,x in files.items():
    if name.endswith(".py"):compile(x,name,"exec")
manifest="".join(hashlib.sha256(x).hexdigest()+"  "+n+"\n" for n,x in files.items()).encode()
(work/"inputs.sha256").write_bytes(manifest)
files["inputs.sha256"]=manifest
with tarfile.open(work/"bundle.tar","w:xz",preset=3) as ar:
    for n,x in files.items():
        f=tarfile.TarInfo(n)
        f.size=len(x)
        f.mode=0o755 if n=="opening" else 0o644
        ar.addfile(f,io.BytesIO(x))
data=(work/"bundle.tar").read_bytes()
print(len(data),hashlib.sha256(data).hexdigest())
