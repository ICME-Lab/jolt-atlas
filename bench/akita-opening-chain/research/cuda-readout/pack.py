"""Bundle a Linux writer, the original statement and expected complete digests."""
import csv, hashlib, io, json, sys, tarfile
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
source,ref,dst=map(Path,sys.argv[1:4])
seed=sys.argv[4]=='seed'
assert sys.argv[4] in ('seed','reuse') and __debug__
items=['525','996','1007','1245']
modes=['direct','dyadic','exact32','affine32','exact16','matched']
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(name):
    with (ref/(name+'.csv')).open() as f:return list(csv.DictReader(f))
weights=source/'private/W'
raw=weights.read_bytes()
data=dict(items=items,modes=modes,sha=sha(raw),size=len(raw),cases={},samples={})
assert data['sha']==rows('../vocabulary-blocks/weights')[0]['embedding']
for r in rows('rotation'):
    i,m=r['item'],r['mode']
    key=i+'-'+str(modes.index(m))
    q={k:r[k] for k in 'packet_sha256 targets wire mismatch first_or_end live padded groups changes negative original'.split()}
    assert data['cases'].setdefault(key,q)==q
assert len(data['cases'])==len(modes)*len(items)
files={}
for r in rows('sources'):
    i=r['item']
    if i not in items:continue
    for folder,digest in [('public','source_sha256'),('private','proposal_sha256')]:
        name=folder+'/'+i
        b=(source/name).read_bytes()
        assert sha(b)==r[digest]
        files[name]=b
    data['samples'][i]={k:r[k] for k in ('proposal_sha256','decisions_sha256')}
assert len(data['samples'])==len(items)
if seed:
    # Exactly invertible signed-byte plane with sparse 16-bit escapes.
    w=np.frombuffer(raw,'<i2');small=w.astype('i1')
    ix=np.flatnonzero(small!=w).astype('<u4')
    files['plane']=small.tobytes()
    files['pos']=ix.tobytes()
    files['rescue']=w[ix].tobytes()
    check=small.astype('<i2');check[ix]=w[ix]
    assert sha(check)==data['sha']
    print(len(w),len(ix))
for k in ('catalog','registered','catpin','public/model'):
    files[k]=(source/k).read_bytes()
for k in ('readout','grid.ptx'):files[k]=(dst/'build'/k).read_bytes()
files['policy.py']=(here.parent/'vocabulary-proof/policy.py').read_bytes()
files['h100.py']=(here/'h100.py').read_bytes()
files['cases.json']=json.dumps(data,sort_keys=True).encode()
manifest=''.join(f'{sha(b)}  {k}\n' for k,b in files.items()).encode()
(dst/'inputs.sha256').write_bytes(manifest)
files['inputs.sha256']=manifest
with tarfile.open(dst/'bundle.tar','w:xz',preset=1) as tf:
    for name,b in files.items():
        info=tarfile.TarInfo(name);info.size=len(b);info.mode=0o700 if name=='readout' else 0o600
        tf.addfile(info,io.BytesIO(b))
print('bundle size', (dst/'bundle.tar').stat().st_size,sha((dst/'bundle.tar').read_bytes()))
