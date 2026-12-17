"""Export packet, allocation and phase controls without the requests or responses."""
import csv,hashlib,json,sys,shutil
from pathlib import Path
if not __debug__:raise RuntimeError("enable assertions")
raw,verified,plan,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
cases=json.loads(plan.read_bytes())
def dump(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,dict.fromkeys(k for r in rows for k in r),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
shutil.copyfile(raw/'machine.json',out/'machine.json')
shutil.copyfile(plan,out/'cases.json')
digests=json.loads((raw/'digests.json').read_bytes())
seen={}
timings=[]; setup=[]; phases=[]; reports=[]; checks=[]
for item in cases:
    name=item['label']
    info=dict(run=name,method=item['method'])
    replay=None
    for row in (raw/(name+'.log')).read_text().splitlines():
        k,*v=row.split()
        if k=='shape':
            assert list(map(int,[v[0],v[2],v[3]]))==item['shape'] and v[4]==item['method']
            info.update(t=int(v[0]),n=int(v[1]),r=int(v[2]),k=int(v[3]))
        if k=='weights':info.update(weight_bytes=v[0],read_s=v[1],GB_s=v[2])
        if k=='loaded':info.update(load_s=v[0],registered_B=v[1],arena_B=v[2])
        if k=='watermarks':info.update(through_lookup_B=v[0],through_moments_B=v[1],through_trace_B=v[2])
        if k=='ready':
            info.update(capture_s=v[0],prepared_B=v[1],arena_peak_B=v[2],fields=v[3],field_slots=v[4])
            setup.append(info)
        if k=='replay':
            i=int(v[0]);case=item['requests'][i]
            if int(v[3]):
                assert case.startswith('bad') and int(v[2])==0
                replay=None
                checks.append(dict(run=name,index=i,case=case,error=v[3]))
                continue
            assert int(v[2])>0
            tag=name+'-'+str(i)
            if case not in seen:
                p=raw/(tag+'.proof')
                assert sha(p)==digests[case]
                data=json.loads((verified/(tag+'.json')).read_bytes())
                r=data['report']
                assert data['packet_bytes']==p.stat().st_size
                predictions=r.pop('predictions')
                assert len(predictions)==data['targets']
                reports.append(dict(case=case,bytes=p.stat().st_size,pin=data['pin'],digest=sha(p),
                                    predictions_sha256=hashlib.sha256(b''.join(n.to_bytes(4,'little') for n in predictions)).hexdigest(),
                                    verify_s=data['seconds'],**r))
                seen[case]=p.stat().st_size
            assert seen[case]==int(v[2])
            replay=dict(run=name,index=i,case=case,wall_ms=v[1],packet_B=v[2],reserved_B=v[4])
            timings.append(replay)
        if k=='phase' and replay:
            phases.append(dict(run=name,index=i,phase=v[0],ms=v[1]))
            replay[v[0]]=v[1]
    print(name,[r['wall_ms'] for r in timings if r['run']==name])
dump('setup.csv',setup)
dump('replay.csv',timings)
dump('verified.csv',reports)
if checks:dump('rejected.csv',checks)
