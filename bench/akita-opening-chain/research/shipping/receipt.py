"""Validate matching packet receipts and retain timings without the requests."""
from pathlib import Path
import sys,csv,json,hashlib,shutil
src,dest=map(Path,sys.argv[1:3])
dest.mkdir(exist_ok=True,parents=True)
local=[]
def h(x):return hashlib.sha256(x).hexdigest()
for arg in sys.argv[3:]:
    local.append([json.loads(s) for s in Path(arg).read_text().splitlines()])
def save(name,rows):
    with (dest/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def take(p):return json.loads(p.read_bytes())
for name in ['machine.json','volume.json','integer.json']:
    if (src/name).is_file():shutil.copyfile(src/name,dest/name)
kernels=[]
allruns=[]
phases=[]
procs=[]
transfers=[]
seen={}
for path in sorted(src.glob('*-hashes.json')):
    label=path.name.removesuffix('-hashes.json')
    a,b=[take(src/f'{label}-{role}.json')for role in ['prove','verify']]
    for j,(op,width,ring,pos,blocks,extent,seconds,audit)in enumerate(a.get('kernels',[])):
        kernels.append(dict(batch=label,idx=j,kernel=op,planes=width,dimension=ring,positions=pos,blocks=blocks,
                            stride_or_mass=extent,device_path_s=seconds,compared=audit))
    for role,z in [('prove',a),('verify',b)]:
        proc={key:z[key] for key in ('wall_s','maxrss_B','user_s','system_s')}
        q=z['rows'][0]
        setup=z['setup'][0] if z['setup'] else {}
        procs.append(dict(label=label,role=role,setup_s=q['setup_s'],public_s=q['registration_s'],
                          load_s=setup.get('load_s'),commit_s=setup.get('commit_s'),
                          gpu_s=setup.get('device_s'),**proc))
    for i,(receipt,u,v) in enumerate(zip(take(path),a['rows'],b['rows'],strict=True)):
        name=receipt['name']
        route=receipt['route']
        for key in ('pin','report','sources','targets','packet_bytes'):
            assert u[key]==v[key]
        assert u['report']==seen.setdefault(name,u['report'])
        assert sum(y['bytes']for y in u['profile'])==u['packet_bytes']
        d=u['report']
        tag=dict(batch=label,index=i,case=name,route=route)
        device=[r['device'] for r in u['profile']]
        def total(key):return sum(r[key]for r in device)
        digest=receipt['hash']
        allruns.append(dict(**tag,sources=u['sources'],targets=u['targets'],matches=d['matches'],first_difference=d['first_difference'],
            generated=int(d['generated']),author_s=u['seconds'],reader_s=v['seconds'],bytes=u['packet_bytes'],
            gpu_max_B=max(r['peak']for r in device),to_gpu_B=total('up'),from_gpu_B=total('down'),dgemm=total('dgemm'),
            launches=total('launches'),pin=u['pin'],sha256=digest))
        for phase in u['profile']:
            phases.append(dict(**tag,phase=phase['phase'],seconds=phase['seconds'],bytes=phase['bytes'],**phase['device']))
        file=src/f'{route}-{name}.proof'
        if file.is_file():
            assert digest==h(file.read_bytes()) and file.stat().st_size==u['packet_bytes']
            for version,answers in enumerate(local):
                match=[x for x in answers if x['packet_bytes']==u['packet_bytes'] and x['report']==u['report'] and x['pin']==u['pin']]
                assert len(match)==1
                entry=match[0]
                transfers.append(dict(**tag,reader=version,verified=1,packet=digest,setup_s=entry['setup_s'],online_s=entry['seconds']))
assert allruns
if kernels:save('kernels',kernels)
save('processes',procs)
save('trials',allruns)
save('phases',phases)
if transfers: save('transfer',transfers)
print(len(allruns),'proofs,',len(transfers),'reader receipts')
for v in allruns:
    print(v['case'],v['route'],round(v['author_s'],4),round(v['reader_s'],4),v['bytes'])
