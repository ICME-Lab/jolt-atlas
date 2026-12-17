"""Read hourly RunPod storage debits, without writing account identifiers."""
import datetime as dt, json, subprocess, sys
from pathlib import Path
ledger, results = map(Path,sys.argv[1:3])
now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z")
rows = json.loads(subprocess.run(["runpodctl","billing","network-volume","--bucket-size","hour",
    "--start-time","2026-12-15T10:00:00Z","--end-time",now], timeout=30,capture_output=True,check=True).stdout)
for source,target,gb in [('storage-300.json','storage.json',300),('storage.json','storage-50.json',50)]:
    v = json.loads((ledger/source).read_bytes())
    assert v['GB']==gb
    records = [{k:d[k] for k in ["startTime","endTime","standardAmount","highPerformanceAmount","totalAmount"]}
               for d in rows if d['networkVolumeId']==v['volume']]
    records.sort(key=lambda r:r['startTime'])
    output = results/target
    old = json.loads(output.read_bytes()) if output.exists() else {}
    assert old.get('provisioned',v['start'])==v['start']
    assert old.get('rows',[])==records[:old.get('count',0)]
    if not old or len(records)>old['count'] or old.get('retired')!=v.get('retired'):
        data = dict(as_of=now,provisioned=v['start'],GB=gb,count=len(records),
                    posted_usd=sum(r['totalAmount'] for r in records),rows=records)
        if 'retired' in v:data['retired']=v['retired']
        output.write_text(json.dumps(data,indent=2)+'\n')
