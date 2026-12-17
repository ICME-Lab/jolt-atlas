"""Inventory the Qwen inputs on the retiring network volume."""
from pathlib import Path
import hashlib,json,os,subprocess,tarfile,time
if os.geteuid()==0 or not __debug__: raise RuntimeError("unprivileged worker required")
out=Path('results');out.mkdir()
subprocess.run(['sha256sum','--check','--quiet','inputs.sha256'],check=True)
root=Path('/workspace')
src=root/'akita-qwen3-v1'
assert src.is_dir() and not src.is_symlink()
def describe(p):
    t=time.monotonic()
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return dict(size=p.stat().st_size,sha256=h.hexdigest(),s=round(time.monotonic()-t,6))
names=[p.name for p in root.iterdir()]
files={};saved=[];used=0
for p in sorted(src.rglob('*')):
    if p.is_symlink():raise ValueError('unexpected symbolic link')
    if not p.is_file():continue
    key=p.relative_to(src).as_posix()
    files[key]=describe(p)
    if p.name=='tiles.bin' or p.name.endswith('.safetensors') or p.parent.name=='stack-word-v1':continue
    if used+p.stat().st_size<145*(1<<20):
        saved.append(key)
        used+=p.stat().st_size
print('Qwen',len(files),sum(v['size'] for v in files.values()),'export',len(saved),used,flush=True)
(out/'objects.json').write_text(json.dumps(dict(names=names,files=files,saved=saved),indent=2)+'\n')
with tarfile.open(out/'cache.tar','w') as cache:
    for name in saved:cache.add(src/name,arcname=name,recursive=False)
(out/'machine.json').write_text(json.dumps(dict(site='US-CA-2',volume_GB=300))+'\n')
