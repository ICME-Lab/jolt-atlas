"""Assemble only the public model interpreter, inputs, configuration and probe."""
import hashlib,io,sys,tarfile
from pathlib import Path
src=Path(__file__).resolve().parent
base=src.parents[1]/"results"
flash,unseen,work=map(Path,sys.argv[1:])
raw=unseen.read_bytes()
assert hashlib.sha256(raw).hexdigest()=="83d4194a1cc7e20661b6bc0860e052dba5a92e18f05f1ba331b6f174beccf5bf"
files={"requests.bin":b"".join(raw[i*4100:i*4100+4096] for i in range(24)),
       "targets.csv":(base/"omega/unseen/targets.csv").read_bytes(),
       "weights.sha256":(flash/"examples/maverick/weights.sha256").read_bytes(),
       "source.json":(base/"maverick-routes/source.json").read_bytes()}
for f in ("h100.py","parts.py"):
    files[f]=(src/f).read_bytes()
for f in (flash/"integrations/vllm/integer_model/integer_model").glob("*.py"):
    files["integer_model/"+f.name]=f.read_bytes()
with tarfile.open(base/"omega/maverick.tar.xz") as ar:
    for key in ("policy.txt","KL.bin"):
        files[key]=ar.extractfile("config/"+key).read()
files=dict(sorted(files.items()))
files["inputs.sha256"]="".join(hashlib.sha256(x).hexdigest()+"  "+name+"\n"
                              for name,x in files.items()).encode()
work.mkdir(exist_ok=True)
(work/"inputs.sha256").write_bytes(files["inputs.sha256"])
with tarfile.open(work/"bundle.tar","w:xz") as ar:
    for name,x in files.items():
        t=tarfile.TarInfo(name)
        t.size=len(x)
        ar.addfile(t,io.BytesIO(x))
print(len(files),(work/"bundle.tar").stat().st_size)
