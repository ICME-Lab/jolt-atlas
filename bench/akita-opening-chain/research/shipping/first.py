"""Retain phase times and digests. The benchmark inputs and model stay local."""
from pathlib import Path
import hashlib,json,sys,re
directory,out=map(Path,sys.argv[1:])
receipt={}
for role in ['author','reader']:
    rows=[json.loads(s)for s in (directory/role).read_text().splitlines()]
    for row,name in zip(rows,['smoke-0','525','996'],strict=True):
        row['case']=name
        r=row['report']
        r['predictions_sha256']=hashlib.sha256(b''.join(i.to_bytes(4,'little')for i in r.pop('predictions'))).hexdigest()
    text=(directory/(role+'.log')).read_text()
    receipt[role]=dict(rows=rows,peak_bytes=int(re.search(r'(\d+) +peak memory footprint',text)[1]),maxrss_bytes=int(re.search(r'(\d+) +maximum resident set size',text)[1]))
for u,v,k in zip(receipt['author']['rows'],receipt['reader']['rows'],'abc',strict=True):
    for key in ('report','case','targets','sources','pin','packet_bytes'):
        assert u[key]==v[key]
    data=(directory/k).read_bytes()
    assert len(data)==u['packet_bytes']==sum(i['bytes']for i in u['profile'])
    u['proof_sha256']=hashlib.sha256(data).hexdigest()
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
