"""Archive the small public I0210 catalogs after the independent stock checks."""
from pathlib import Path
from hashlib import sha256
import csv,io,sys,tarfile
src,dst=map(Path,sys.argv[1:])
files=sorted(src.glob('w[124]g*-20.akita'))
def shapes(name):
    with (dst/name).open() as f: return list(csv.DictReader(f))
entries=shapes('catalog-groups.csv')
capacity=shapes('capacity.csv')
layouts={r['case']:r for r in shapes('layouts.csv')}
assert len(files)==len(capacity)==len(layouts)==11 and len(entries)==66
assert files[0].read_bytes()==(src/'window-prefix-20.akita').read_bytes()
with tarfile.open(dst/'catalogs.tar.xz','w:xz',preset=4) as tar,(dst/'catalogs.csv').open('w') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['name','bytes','sha256'])
    for f,r in zip(files,capacity):
        a=layouts[f.name.split('-')[0]]
        group=[g for g in entries if g['name']==f.name]
        assert f.name==r['name'] and int(a['setup_fields'])==int(r['check_fields'])
        assert len(group)==int(a['groups'])==6 and int(group[-1]['polys'])==int(a['final_width'])
        data=f.read_bytes()
        m=tarfile.TarInfo(f.name)
        m.size=len(data)
        tar.addfile(m,io.BytesIO(data))
        w.writerow([m.name,m.size,sha256(data).hexdigest()])
with tarfile.open(dst/'catalogs.tar.xz') as tar:
    for f in files:assert tar.extractfile(f.name).read()==f.read_bytes()
print('verified public layouts',len(files),'groups',len(entries))
