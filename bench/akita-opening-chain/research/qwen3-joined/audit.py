"""Replay the CUDA comparison against independently pinned Q10 predictions and full packet digests."""
import csv,hashlib,json,os,shutil,struct,subprocess as sp,sys
from pathlib import Path
if not __debug__:raise RuntimeError('enable assertions')
stage,job,raw,scratch,out=[Path(x).resolve() for x in sys.argv[1:6]]
scratch.mkdir(parents=True,exist_ok=True)
out.mkdir(parents=True,exist_ok=True)
source=job/'source'
ref=Path(__file__).resolve().parents[2]/'results'
def table(name):return list(csv.DictReader((ref/name).open()))
def load(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,dict.fromkeys(k for row in rows for k in row),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
truth={r['case']:r for r in table('qwen3-soundness/paired/verified.csv')}
old={r['case']:r for r in table('qwen3-row-cost/run86/verified.csv') if r['arm']=='contracted'}
estimate={r['case']:r for r in table('qwen3-packet/exterior.csv')}
reg=source/'device.reg'
pin=(source/'pin').read_text().strip()
assert sha(reg.read_bytes())==pin
arms=dict(base='s',tagged='t',projected='u',exterior='v',both='w')
axes='--axes' in sys.argv
if axes:
    arms=dict(both='w',model='x',trace='y',joint='z')
    baseline={r['case']:r for r in table('qwen3-joined/run87/verified.csv') if r['arm']=='both'}
control,final=list(arms)[0],list(arms)[-1]
readers={a:stage/(a+'.reader') for a in arms}
assert len({sha(p.read_bytes()) for p in readers.values()})==len(arms)
def request(key):
    p=scratch/(key+'.json')
    if not p.exists():
        b=(source/(key+'.ids')).read_bytes()
        np,nr,limit,policy,seed,tag,*ids=struct.unpack('<'+'I'*(len(b)//4),b)
        q=dict(prompt=ids[:np],response=ids[np:np+nr],limit=limit,
               policy='greedy' if not policy else dict(sample=dict(seed=seed,key=tag)))
        p.write_text(json.dumps(q))
        dest=scratch/(key+'.ids')
        dest.unlink(missing_ok=True)
        sp.run([readers[control],'encode',p,dest],capture_output=True,check=True)
        assert dest.read_bytes()==b
    return p
def method(key):
    return {'basefresh':'','vfresh':'-vectors'}.get(key,'-pair')
actions=[]
def read(arm,key,file,test='valid',want=True,op=None,req=None,n=1):
    if isinstance(file,bytes):
        p=scratch/'mutant.bin'
        p.write_bytes(file)
        file=p
    cmd=op or (('check' if truth[key]['generated']=='True' else 'verify')+method(key))
    run=sp.run([readers[arm],cmd,reg,pin,*([req or request(key),file]*n)],capture_output=True,
               text=True,timeout=150,env=dict(os.environ,RAYON_NUM_THREADS='3'))
    reason=run.stderr.strip().removeprefix('qwen3-proof: ')
    assert run.returncode==int(not want),(arm,key,test,cmd,run.returncode,reason[:240])
    assert want or (0<len(reason)<240 and '\n' not in reason),reason[:240]
    actions.append(dict(arm=arm,case=key,test=test,action=cmd,accepted=int(want),reason=reason))
    if not want:return
    rs=[json.loads(row) for row in run.stdout.splitlines()]
    assert len(rs)==n
    for r in rs:
        t=truth[key]
        assert r['packet_bytes']==file.stat().st_size and r['pin']==pin==t['pin']
        report=r['report']
        ids=report['predictions']
        for fld in ('boundary','generated','matches','first_difference'):
            assert t[fld]==('' if report[fld] is None else str(report[fld]))
        assert len(ids)==r['targets'] and sha(struct.pack('<'+'I'*len(ids),*ids))==t['predictions_sha256']
    return rs[0] if n==1 else rs
cases=load(source/'bench.json')
digests=load(raw/'digests.json')
if '--time' in sys.argv:
    samples=[]
    for key,n in [('vfresh',6),('basefresh',4),('fresh',4)]:
        for sweep,order in enumerate([list(arms),list(arms)[::-1]]):
            for a in order:
                file=raw/(a+'-'+key+'.proof')
                assert sha(file.read_bytes())==digests[file.stem]
                for i,r in enumerate(read(a,key,file,n=n)):
                    sample=dict(arm=a,case=key,sweep=sweep,index=i,ms=r['seconds']*1000)
                    for p in r['profile']:sample[p['phase']]=sample.get(p['phase'],0)+p['seconds']*1000
                    samples.append(sample)
                print(key,sweep,a,round(sample['ms'],3),flush=True)
    save('reader-replays',samples)
    sys.exit(0)
for p in [source/'bench.json',job/'inputs.sha256',raw/'machine.json',raw/'digests.json']:
    shutil.copyfile(p,out/p.name)
setup=[];timings=[];errors=[];faults=[];paths={};phases=[];verified=[]
for c in cases:
    a,label=c['arm'],c['label']
    meta=dict(block=label,arm=a,method=c['method'])
    records=(raw/(label+'.log')).read_text().splitlines()
    if c.get('short'):
        assert records==['author: joined height']
        errors.append(dict(**meta,case='mini',error='joined height'))
        continue
    replay=None
    idx=0
    for line in records:
        if not line.strip():continue
        op,*v=line.split()
        if op=='shape':
            t,n,r,k=map(int,v[:4])
            assert [t,r,k]==c['shape'] and v[4]==c['method']
            meta.update(sources=t,pad=n,targets=r,keep=k)
        if op=='weights':meta.update(weight_B=v[0],read_s=v[1],read_GB_s=v[2])
        if op=='loaded':meta.update(load_s=v[0],registered_B=v[1],arena_B=v[2])
        if op=='watermarks':meta.update(lookup_B=v[0],moments_B=v[1],trace_B=v[2])
        if op=='ready':
            meta.update(capture_s=v[0],prepared_B=v[1],arena_peak_B=v[2],fields=v[3],slots=v[4])
            setup.append(meta.copy())
        if op=='replay':
            key=c['requests'][idx]
            assert idx==int(v[0])
            rec=dict(block=label,arm=a,case=key,index=idx,wall_ms=v[1],packet_B=v[2],reserved_B=v[4])
            replay=None
            idx+=1
            if key.startswith('bad'):
                assert v[2:4]==['0','1']
                errors.append({**rec,'error':v[3]})
            elif c.get('fault'):
                p=raw/(label+'.proof')
                assert (v[3]=='0')==p.is_file()
                if p.is_file():
                    assert sha(p.read_bytes())==digests[label] and p.stat().st_size==int(v[2])
                    read(final,key,p,'regenerated '+label,False)
                else:assert v[2]=='0' and label not in digests
                faults.append(dict(**rec,fault=c['fault'],error=v[3]))
            else:
                assert v[3]=='0'
                p=raw/(a+'-'+key+'.proof')
                assert p.stat().st_size==int(v[2])
                if a=='fault':
                    assert p.read_bytes()==paths[final,key].read_bytes()
                    continue
                paths[a,key]=p
                timings.append(rec)
                replay=rec
        if op=='phase' and replay is not None:
            assert v[0] not in replay and float(v[1])>=0
            replay[v[0]]=v[1]
    assert idx==len(c['requests'])
assert tuple(map(len,(setup,paths,errors,faults,timings)))==((51,44,8,14,160) if axes else (55,56,9,8,201))
assert {p.stem for p in raw.glob('*.proof')}==set(digests)
for name,rows in [('setup',setup),('replays',timings),('errors',errors),('faults',faults)]:save(name,rows)
for (a,key),file in paths.items():
    b=file.read_bytes()
    assert sha(b)==digests[file.stem]
    if a=='base':assert sha(b)==old[key]['sha256']
    if a=='both' and axes:assert sha(b)==baseline[key]['sha256']
    r=read(a,key,file)
    profile=r['profile']
    pair=method(key)=='-pair'
    assert len(profile)==(22 if pair else 11)
    prefix=sum(p['bytes'] for p in profile[:4])
    suffix=sum(p['bytes'] for p in profile[4:11])
    native=profile[10]['bytes']
    if pair:
        assert b[:8]==('Q3pair'+arms[a]+'2').encode()
        h,t=struct.unpack_from('<II',b,8)
        assert h==prefix==sum(p['bytes'] for p in profile[11:15]) and t==prefix+suffix
        assert len(b)==16+t+sum(p['bytes'] for p in profile[15:]) and b[16+h:16+t]!=b[16+t:]
        if key=='fresh':assert b[16:16+t]==paths[a,'vfresh'].read_bytes()
    else:assert prefix+suffix==len(b)
    start=16 if pair else 0
    assert b[start:start+8]==('Q3cuda'+arms[a]+('1' if key=='basefresh' else '2')).encode()
    for i,p in enumerate(profile):phases.append(dict(arm=a,case=key,lane=1+i//11,**p))
    report=r['report']
    verified.append(dict(arm=a,case=key,sources=r['sources'],targets=r['targets'],bytes=len(b),
        prefix=prefix,first_app=suffix-native,first_native=native,seconds=r['seconds'],
        matches=report['matches'],generated=report['generated'],predictions=truth[key]['predictions_sha256'],sha256=sha(b),
        forecast=estimate[key]['predicted'] if a=='both' else ''))
    print(a,key,len(b),prefix,suffix-native,round(r['seconds'],4),flush=True)
    if not report['generated']:read(a,key,file,'strict mismatch',False,'check'+method(key))
    if key in ('vfresh','fresh'):
        for i in [prefix-1,prefix,prefix+sum(p['bytes'] for p in profile[4:6]),prefix+suffix-native-1,
                  prefix+suffix-native,len(b)-start-1]:
            j=start+i
            read(a,key,b[:j]+bytes([b[j]^1])+b[j+1:],'flip '+str(j),False)
        if pair:
            read(a,key,b[:16+t]+b[16+h:16+t],'duplicate lane',False)
            read(a,key,b[:16+t],'missing lane',False)
        else:
            for other in arms:
                if a!=other:read(other,key,file,'swap '+a,False)
            read(a,key,file,'changed last token',False,req=request('last'))
            shorter=load(request(key))
            shorter['response']=shorter['response'][:-1]
            q=scratch/'shorter.json'
            q.write_text(json.dumps(shorter))
            read(a,key,file,'shorter response',False,req=q)
            shorter['response']=load(request(key))['response']
            shorter['policy']=dict(sample=dict(seed=7001,key=15))
            q.write_text(json.dumps(shorter))
            read(a,key,file,'wrong policy',False,req=q)
            read(a,key,b+b'\0','trailing byte',False)
        read(a,key,b[:-1],'short packet',False)
save('verified',verified)
save('reader-phases',phases)
save('actions',actions)
