"""Make the minimal public-only seed worker. The worker tree supplies the pinned model index."""
import hashlib,io,sys,tarfile
from pathlib import Path
here=Path(__file__).resolve().parent
worker,out=map(Path,sys.argv[1:])
files={"h100.py":(here/"cache.py").read_bytes()}
for n in ["parts.py","source.json","weights.sha256","pieces.csv","heights.bin","policy.txt","KL.bin"]:
    files[n]=(worker/n).read_bytes()
files["wsums.txt"]=(here.parents[1]/"results/maverick-products/calibration/wsums.txt").read_bytes()
assert hashlib.sha256(files["wsums.txt"]).hexdigest()=="689cd1d0e84e6c6059cd1c4056c8532a436d88f7fa3803d835d2964be33eb519"
files["inputs.sha256"]="".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n,b in files.items()).encode()
(out/"inputs.sha256").write_bytes(files["inputs.sha256"])
with tarfile.open(out/"bundle.tar","w:xz",preset=3) as ar:
    for n,b in files.items():
        f=tarfile.TarInfo(n)
        f.size=len(b)
        ar.addfile(f,io.BytesIO(b))
print("seed",len(files),len((out/"bundle.tar").read_bytes()))
