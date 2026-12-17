"""Create the device source bundle for one bounded H100 lease."""
import hashlib
import io
import json
import tarfile
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
app, plan, dest = map(Path,sys.argv[1:4])
cuda = app/'build/akita-cuda'
dev = app/'device'
dest.mkdir(exist_ok=True)
sizes = [int(x) for x in sys.argv[4:] if not x.startswith('--')]
files = {p.name:p for p in sorted(cuda.glob('*.cu*')) if p.suffix in ('.cu','.cuh') and '-check' not in p.name}
files['Makefile'] = cuda/'Makefile'
files['h100.py'] = here/'h100.py'
files['stack.cuh'] = dev/'stack.cuh'
files['fixture.cu'] = dev/'fixture.cu'
fresh={int(x.split('=')[1]) for x in sys.argv[4:] if x.startswith('--fresh=')}
for arg in sys.argv[4:]:
    if arg.startswith('--grouped='):
        files['grouped.txt']=Path(arg.split('=',1)[1])
if '--counts' in sys.argv:files['app/check-counts.cu']=here/'check-counts.cu'
if '--author' in sys.argv:
    for path in sorted(dev.glob('*.cuh'))+[dev/'main.cu']:
        if path.name!='stack.cuh':files['app/'+path.name]=path
    if '--release' in sys.argv:
        files['app/build.sh']=dev/'build.sh'
        files['app/stack.cuh']=dev/'stack.cuh'
        if '--kit' in sys.argv:
            files['run-author.sh']=app/'run-author.sh'
            for name,control in [('request.ids','fresh.ids'),('device.reg','device.reg')]:
                f=app/'demo'/name
                assert f.read_bytes()==(plan.parent/control).read_bytes()
                files['demo/'+name]=f
            for n in sizes:
                for suffix in ('layout','setup'):
                    name=f'{n}.{suffix}'
                    assert (app/'build/plan'/name).read_bytes()==(plan/name).read_bytes()
    for name in ('device.reg','pin','bench.json'):
        files[name]=plan.parent/name
    for case in json.loads(files['bench.json'].read_bytes()):
        for request in case['requests']:
            assert request.isalnum()
            files[request+'.ids']=plan.parent/(request+'.ids')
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
        if name.endswith('.setup') and '--cache' in sys.argv and int(p.stem) not in fresh:
            name+='.sha'
            b=hashlib.sha256(b).hexdigest().encode()
        checks+=hashlib.sha256(b).hexdigest()+'  '+name+'\n'
        add(name,b)
    (dest/'inputs.sha256').write_text(checks)
    add('inputs.sha256',checks.encode())
print(sizes,(dest/'bundle.tar').stat().st_size)
