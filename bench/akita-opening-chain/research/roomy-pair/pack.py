"""Reconstruct the public I0142 trial minus the reproducible i16 matrix, then add I0223."""
from hashlib import sha256
from pathlib import Path
import io,subprocess as sp,sys,tarfile
here=Path(__file__).resolve().parent
old,work,out=map(Path,sys.argv[1:])
base=here.parent.parent/'results/roomy/h100/inputs.sha256'
assert (old/'inputs.sha256').read_bytes()==base.read_bytes()
files={}
for row in base.read_text().splitlines():
    digest,name=row.split()
    assert sha256((old/name).read_bytes()).hexdigest()==digest,name
    key=name.startswith(('keys/','public/'))
    if name!='keys/matrix.i16':
        files['old/'+name if key else name]=old/name
        if key:files[name]=work/'local'/name
for name in ('pair-musl','pair-gnu','pin'):files[name]=work/name
for name in ('pair.py','dispatch.py','h100.py'):files[name]=here/name
files['reference.csv']=out/'verified.csv'
assert (out/'joint.akita').read_bytes()==files['public/joint.akita'].read_bytes()
assert (out/'pin.txt').read_bytes()==files['pin'].read_bytes()
target=work/'bundle.tar'
with target.open('wb') as dest,sp.Popen(['xz','-T3','-3','-c'],stdin=sp.PIPE,stdout=dest) as xz:
    with tarfile.open(fileobj=xz.stdin,mode='w|',format=tarfile.USTAR_FORMAT) as tar:
        hashes=[]
        for key in sorted(files)+['inputs.sha256']:
            item=tarfile.TarInfo(key)
            item.mode=0o700 if key.startswith('native/') or key in ('roomy','pair-musl','pair-gnu') else 0o600
            data=files[key].read_bytes() if key in files else ''.join(hashes).encode()
            if key.endswith('.py'):compile(data,key,'exec')
            item.size=len(data)
            tar.addfile(item,io.BytesIO(data))
            if key in files:hashes.append(f'{sha256(data).hexdigest()}  {key}\n')
    xz.stdin.close()
    assert xz.wait()==0
(work/'inputs.sha256').write_text(''.join(hashes))
print(len(files),target.stat().st_size,sha256(target.read_bytes()).hexdigest())
