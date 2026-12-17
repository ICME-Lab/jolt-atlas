"""Reuse the I0567 non-seeding archive and bind the CPU packet receipts."""
import csv,hashlib,io,json,sys,tarfile
from pathlib import Path
q=Path(sys.argv[1])
h=q/'slab-device'
here=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(n):
    with (here/'../../results'/n).open() as f:return list(csv.DictReader(f))
with tarfile.open(q/'split-opening/bundle.tar','r:xz') as source:
    files={t.name:source.extractfile(t).read() for t in source}
manifest=files.pop('inputs.sha256')
assert manifest==''.join(f'{sha(b)}  {k}\n' for k,b in files.items()).encode()
assert not {'plane','rescue','pos','private/W'}.intersection(files)
for k in ['readout','grid.ptx']:assert files[k]==(h/k).read_bytes()
for k in ['meter','slabs','cpu']:files[k]=(h/k).read_bytes()
for r in rows('tied-terminal/sources.csv'):
    if r['item'] in ['525','1245']:
        k='public/'+r['item']
        files['tied/'+k]=b=(q/'tied-terminal'/k).read_bytes()
        assert sha(b)==r['source_sha256']
ref=[r for r in rows('product-slabs/panel.csv') if r['item'] in ['525','1245']]
assert len(ref)==20
files['tied.json']=json.dumps(ref,sort_keys=True).encode()
header=(here.parent/'cuda-readout/h100.py').read_text().split('def command(')[0]
header=header[:header.index('if fill:')]+'assert not fill\n'+header[header.index('t=time.perf_counter()\na=target'):]
meas=(here.parent/'opening-transcript/measure.py').read_text()
decode=meas[meas.index('    stats={}'):meas.index('    print(name,data')]
decode=decode.replace("['stage1_sumcheck',", "['prepare_fold','opening_rows','grind','ring_finalize','stage2_prepare','stage1_sumcheck',")
script=header+'def decode(item,mode,rep,detail,r,text):\n'+decode+'    return data\n'+(here/'worker.py').read_text()
assert sys.argv[2:] in ([],['resume'])
script='resume_controls='+str(len(sys.argv)==3)+'\n'+script
compile(script,'h100.py','exec')
files['h100.py']=script.encode()
(h/'h100.py').write_text(script)
manifest=''.join(f'{sha(b)}  {k}\n' for k,b in files.items()).encode()
(h/'inputs.sha256').write_bytes(manifest)
files['inputs.sha256']=manifest
with tarfile.open(h/'bundle.tar','w:xz',preset=1) as tf:
    for name,b in files.items():
        t=tarfile.TarInfo(name);t.size=len(b)
        t.mode=0o700 if name in ('readout','meter','slabs','cpu') else 0o600
        tf.addfile(t,io.BytesIO(b))
print('bundle',len(files),(h/'bundle.tar').stat().st_size,sha((h/'bundle.tar').read_bytes()))
