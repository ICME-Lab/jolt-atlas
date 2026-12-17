"""Create the device source bundle for one bounded H100 lease."""
import hashlib
import io
import tarfile
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
app, plan, dest = map(Path,sys.argv[1:4])
cuda = app/'build/akita-cuda'
dev = app/'device'
dest.mkdir(exist_ok=True)
sizes = [int(x) for x in sys.argv[4:] if x!='--cache']
files = {p.name:p for p in sorted(cuda.glob('*.cu*')) if p.suffix in ('.cu','.cuh') and '-check' not in p.name}
files['Makefile'] = cuda/'Makefile'
files['h100.py'] = here/'h100.py'
files['stack.cuh'] = dev/'stack.cuh'
files['fixture.cu'] = dev/'fixture.cu'
for n in sizes:
    for ext in ('layout','setup'):
        name=f'{n}.{ext}'
        files[name]=plan/name
assert sizes
checks=''
with tarfile.open(dest/'bundle.tar','w:xz',preset=0) as f:
    def add(name,b):
        obj=tarfile.TarInfo(name)
        obj.mode=0o600
        obj.size=len(b)
        f.addfile(obj,io.BytesIO(b))
    for name,p in sorted(files.items()):
        b=p.read_bytes()
        if name.endswith('.py'):compile(b,name,'exec')
        assert b
        if name.endswith('.setup') and '--cache' in sys.argv:
            name+='.sha'
            b=hashlib.sha256(b).hexdigest().encode()
        checks+=hashlib.sha256(b).hexdigest()+'  '+name+'\n'
        add(name,b)
    (dest/'inputs.sha256').write_text(checks)
    add('inputs.sha256',checks.encode())
print(sizes,(dest/'bundle.tar').stat().st_size)
