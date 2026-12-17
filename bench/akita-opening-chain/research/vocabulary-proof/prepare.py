"""Public directions and independent candidate lists at the complete readout boundary."""
from pathlib import Path
import numpy as np
import csv,hashlib,json,math,struct,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'folded-prefix'))
import registered as reg
root,source,work,out=map(Path,sys.argv[1:])
def records(name):return list(csv.DictReader((out.parent/name).open()))
def sha(a):return hashlib.sha256(a).hexdigest()
pub=work/'public'
priv=work/'private'
for d in (pub,priv):d.mkdir(exist_ok=True)
raw=reg.read(root)
V=151936
A=raw('model.embed_tokens')
W=np.empty((V,1024),'<i2')
for i in range(0,V,2048):W[i:i+2048]=reg.grid(A[i:i+2048],10)
g=reg.grid(raw('model.norm'),10)
R=np.array([math.isqrt(int(t)-1)+1 if t else 0 for t in np.einsum('ij,ij->i',W,W,dtype=np.int64)],'<i4')
meta=records('vocabulary-blocks/weights.csv')[0]
assert [sha(a) for a in (W,g,R)]==[meta[k] for k in ('embedding','gamma','radius')]
W.tofile(priv/'W')
(pub/'model').write_bytes(g.astype('<i2').tobytes()+R.astype('<u2').tobytes())
panel=(source.parent/'answer-proof/fixed.json').read_bytes()
assert sha(panel)=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
rows=[]
for i,((item,p,s),ref) in enumerate(zip(json.loads(panel),records('connected-claim/items.csv'),strict=True)):
    a=np.load(source/f'row-{i}.npz')
    ids,z,pol=a['ids'],a['z'],a['policy']
    assert item==int(ref['item']) and len(s)==int(ref['targets'])
    assert sha(np.stack([ids,z],axis=2).astype('<i4'))==ref['leaders_sha256']
    assert sha(pol)==ref['certificate_sha256']
    H=a['h'].astype('<i4')
    assert H.shape==(len(s),1024) and (H.astype(np.int64)**2).sum(1).max()<=32786**2
    inp=struct.pack('<3I',item,len(p),len(s))+np.array(p+s,'<u4').tobytes()+H.tobytes()
    guess=b''.join(struct.pack('<Bi',k,l)+np.array(js[:k],'<u4').tobytes()
                   for js,k,l in zip(ids,pol[:,5],pol[:,6],strict=True))
    (pub/str(item)).write_bytes(inp)
    (priv/str(item)).write_bytes(guess)
    rows.append(dict(item=item,prompt=len(p),targets=len(s),source_bytes=len(inp),source_sha256=sha(inp),
            proposal_bytes=len(guess),proposal_sha256=sha(guess),decisions_sha256=sha(pol[:,0].astype('<i4'))))
reg.save(out,'sources',rows)
print(len(rows),sum(q['targets'] for q in rows),sha((pub/'model').read_bytes()))
