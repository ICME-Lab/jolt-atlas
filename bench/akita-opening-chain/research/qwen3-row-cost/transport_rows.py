"""Reconstruct authenticated packets from the lossless transport and check their digests."""
from pathlib import Path
import sys,csv,json,hashlib,subprocess
if not __debug__:raise RuntimeError('enable checks')
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'qwen3-packet'))
from transport import transform, pack, unpack, run
meta,inputs,old,raw,out=map(Path,sys.argv[1:])
refs={(r['arm'],r['case']):r for r in csv.DictReader((out/'verified.csv').open())}
def index(plan,root):
    for c in json.loads((plan/'bench.json').read_bytes()):
        if c.get('fault'):continue
        for i,k in enumerate(c['requests']):
            p=root/(c['label']+'-'+str(i)+'.proof')
            if p.exists():yield (c.get('arm','control'),k),p
paths=dict(index(inputs,old))
paths.update(index(meta,raw))
def digest(data):return hashlib.sha256(data).hexdigest()
rows=[]
zstd=subprocess.check_output(['zstd','--version'],text=True).strip()
for (arm,key),ref in refs.items():
    p=paths[arm,key].read_bytes()
    assert digest(p)==ref['sha256']
    ids=(inputs/(key+'.ids')).read_bytes()
    straight=run(p)
    assert run(straight,True)==p
    wire,sizes=pack(transform(ids,p))
    decoded=transform(ids,split=unpack(wire))
    assert decoded==p and digest(decoded)==ref['sha256']
    header=16 if p[:6]==b'Q3pair' else 0
    assert sizes['sealed']==len(p)-header-int(ref['prefix'])
    assert sum(sizes.values())==len(wire)
    rows.append(dict(arm=arm,case=key,raw=len(p),zstd=len(straight),separate=len(wire),**sizes,
                     decoded=digest(decoded),encoder=zstd))
    print(arm,key,len(p),len(straight),len(wire),flush=True)
with (out/'transport.csv').open('w') as f:
    w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
