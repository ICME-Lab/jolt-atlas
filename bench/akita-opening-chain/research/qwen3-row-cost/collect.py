"""Collect all replay samples, separate rejects and keep both suffixes."""
from pathlib import Path
import csv,json,shutil,sys
if not __debug__:raise RuntimeError('enable assertions')
job,raw,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,dict.fromkeys(k for row in rows for k in row),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
plan=job/'source/bench.json'
cases=json.loads(plan.read_bytes())
for f in (plan,job/'inputs.sha256',raw/'machine.json',raw/'digests.json'):
    shutil.copyfile(f,out/f.name)
timings=[];errors=[];setup=[];faults=[]
seen={}
for case in cases:
    label=case['label'];arm=case['arm'];mode=case['method']
    meta=dict(block=label,arm=arm,method=mode)
    replay=None;idx=0
    for line in (raw/(label+'.log')).read_text().splitlines():
        action,*v=line.split()
        if action=='shape':
            t,n,r,k=map(int,v[:4])
            assert [t,r,k]==case['shape'] and v[4]==mode
            meta.update(sources=t,pad=n,targets=r,keep=k)
        if action=='weights':meta.update(weight_B=v[0],read_s=v[1],read_GB_s=v[2])
        if action=='loaded':meta.update(load_s=v[0],registered_B=v[1],arena_B=v[2])
        if action=='watermarks':meta.update(lookup_B=v[0],moments_B=v[1],trace_B=v[2])
        if action=='ready':
            meta.update(capture_s=v[0],prepared_B=v[1],arena_peak_B=v[2],fields=v[3],slots=v[4])
            setup.append(meta.copy())
        if action=='replay':
            assert int(v[0])==idx
            key=case['requests'][idx]
            replay=dict(block=label,arm=arm,case=key,index=idx,wall_ms=v[1],packet_B=v[2],reserved_B=v[4])
            idx+=1
            if key.startswith('bad'):
                assert int(v[2])==0 and int(v[3])==1
                errors.append({**replay,'error':v[3]})
                replay=None
            elif 'fault' in case:
                if label=='contracted-fault50':
                    assert case['fault']==50 and int(v[3])==34 and int(v[2])==0
                    assert not (raw/(label+'-0.proof')).exists()
                    shutil.copyfile(raw/(label+'.log'),out/(label+'.log'))
                else:
                    assert int(v[3])==0 and int(v[2])>0
                faults.append({**replay,'fault':case['fault'],**({'error':v[3]} if arm=='contracted' else {})})
                replay=None
            else:
                assert int(v[3])==0 and int(v[2])>0
                assert seen.setdefault((arm,key),v[2])==v[2]
                timings.append(replay)
        if action=='phase' and replay is not None:
            assert v[0] not in replay and float(v[1])>=0
            replay[v[0]]=v[1]
    assert idx==len(case['requests'])
assert len(timings)+len(errors)+len(faults)==sum(len(c['requests']) for c in cases)
pricing=any(c['arm']=='price' for c in cases)
hidden=pricing or any(c['arm']=='hidden' for c in cases)
cover=any(c['arm']=='eight' for c in cases)
extended=any(c['arm']=='final' for c in cases)
if any(c['arm']=='contracted' for c in cases):
    assert len(setup)==len(cases) and len(faults)==14 and len(errors)==19
elif any(c['arm']=='joined' for c in cases):
    assert len(setup)==len(cases) and len(faults)==7 and len(errors)==19
elif any(c['arm']=='stride' for c in cases):
    assert len(setup)==len(cases) and len(faults)==30 and len(errors)==13
elif any(c['arm']=='wide' for c in cases):
    assert len(setup)==len(cases) and len(faults)==23 and len(errors)==13
elif any(c['arm']=='tree' for c in cases):
    assert len(setup)==len(cases) and len(faults)==20 and len(errors)==19
elif any(c['arm']=='counts' for c in cases):
    assert len(setup)==len(cases) and len(faults)==16 and len(errors)==13
else:
    assert len(setup)==len(cases) and len(faults)==(11 if hidden else 5 if cover else 3 if extended else 6) and len(errors)==(19 if pricing else 7 if hidden or (extended and not cover) else 19)
assert all('return' in r and ('second_range' in r)==(r['case'] not in ('basefresh','vfresh')) for r in timings)
assert len(json.loads((raw/'digests.json').read_bytes()))==len(seen)+sum(int(x["packet_B"])>0 for x in faults)
for stem,rows in [('setup',setup),('replays',timings),('bad-requests',errors),('inconsistent',faults)]:
    save(stem,rows)
print(len(setup),len(timings),len(errors),len(faults))
