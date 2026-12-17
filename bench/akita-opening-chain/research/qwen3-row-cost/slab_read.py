"""I0638. Check mixed slab packets against the unchanged stride prefix and forecast."""
from pathlib import Path
import csv,json,sys,hashlib,os,subprocess as sp,struct
import numpy as np
if not __debug__:raise RuntimeError('enable checks')
stage,meta,plans,inputs,old,raw,scratch,out,reader=map(Path,sys.argv[1:])
scratch.mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True,parents=True)
here=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def load(f):return json.loads(f.read_bytes())
def write(f,rows):
    with (out/(f+'.csv')).open('w') as h:
        w=csv.DictWriter(h,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
truth={r['case']:r for r in csv.DictReader((here.parents[1]/'results/qwen3-soundness/paired/verified.csv').open())}
requests={r['name']:Path(r['input']) for r in load(plans) if r['control']=='run66'}
pin=(inputs/'pin').read_text().strip()
assert sha((inputs/'device.reg').read_bytes())==pin
digests=load(raw/'digests.json')
contract=any(c['arm']=='contracted' for c in load(meta/'bench.json'))
domain=dict(joined='q',weighted='r',contracted='s') if contract else dict(stride='o',packed='p',joined='q')
base=next(iter(domain))
trial='weighted' if contract else 'slab'
fault_count=13 if contract else 7
def request(key):return requests['fresh' if key in ('basefresh','vfresh') else key]
def kind(key):return {'basefresh':'','vfresh':'-vectors'}.get(key,'-pair')
checks=[]
def check(arm,key,path,why='valid',want=True,cmd=None,req=None):
    if isinstance(path,bytes):
        p=scratch/'negative.bin'
        p.write_bytes(path);path=p
    op=cmd or (('check' if truth[key]['generated']=='True' else 'verify')+kind(key))
    run=sp.run([stage/(arm+'.reader'),op,inputs/'device.reg',pin,req or request(key),path],
               capture_output=True,text=True,timeout=100,env=dict(os.environ,RAYON_NUM_THREADS='3'))
    reason=run.stderr.strip().removeprefix('qwen3-proof: ')
    assert run.returncode==int(not want),(arm,key,op,why,reason[-250:])
    assert want or (reason and len(reason)<240 and '\n' not in reason),reason[:250]
    checks.append(dict(arm=arm,case=key,test=why,action=op,accepted=int(want),reason=reason))
    if want:return json.loads(run.stdout)
paths={}
verified=[];phases=[]
def audit(arm,key,p,r,record):
    ref=truth[key]
    assert r['packet_bytes']==p.stat().st_size and r['pin']==pin
    report=r['report']
    ids=report['predictions']
    assert all(str(report[f])==ref[f] for f in ('boundary','generated','matches'))
    assert ('' if report['first_difference'] is None else str(report['first_difference']))==ref['first_difference']
    assert len(ids)==r['targets'] and sha(np.array(ids,'<u4').tobytes())==ref['predictions_sha256']
    if not record:return
    b=p.read_bytes()
    proof=r['profile']
    assert len(proof)==(22 if kind(key)=='-pair' else 11)
    prefix=sum(x['bytes'] for x in proof[:4])
    suffix=sum(x['bytes'] for x in proof[4:11])
    native=proof[10]['bytes']
    if kind(key)=='-pair':
        assert b[:8]==('Q3pair'+domain[arm]+'2').encode()
        h,t=struct.unpack_from('<II',b,8)
        assert h==prefix and t==prefix+suffix
        assert h==sum(x['bytes'] for x in proof[11:15])
        assert len(b)==16+t+sum(x['bytes'] for x in proof[15:])
        assert b[16+h:16+t]!=b[16+t:]
        if key=='fresh':assert b[16:16+t]==paths[arm,'vfresh'].read_bytes()
    else:assert prefix+suffix==len(b)
    for j,phase in enumerate(proof):
        phases.append(dict(arm=arm,case=key,lane=1+j//11,**phase))
    verified.append(dict(arm=arm,case=key,sources=r['sources'],targets=r['targets'],bytes=len(b),
        prefix=prefix,first_app=suffix-native,first_native=native,seconds=r['seconds'],
        matches=report['matches'],generated=report['generated'],predictions=ref['predictions_sha256'],sha256=sha(b)))
    if ref['generated']=='False':check(arm,key,p,'strict mismatch',False,'check'+kind(key))
for case in load(meta/'bench.json'):
    arm=case['arm']
    if case.get('fault'):continue
    for idx,key in enumerate(case['requests']):
        if key.startswith('bad') or (arm,key) in paths:continue
        p=raw/(case['label']+'-'+str(idx)+'.proof')
        assert sha(p.read_bytes())==digests[arm+'-'+key]
        path=scratch/(arm+'-'+key+'.ids')
        if not path.exists():sp.run([stage/(arm+'.reader'),'encode',request(key),path],check=True,capture_output=True)
        assert path.read_bytes()==(inputs/(key+'.ids')).read_bytes()
        paths[arm,key]=p
        r=check(arm,key,p)
        audit(arm,key,p,r,True)
        print(arm,key,len(r['report']['predictions']),r['packet_bytes'],round(r['seconds'],4),flush=True)
        (scratch/(arm+'-'+key+'.json')).write_text(json.dumps(r))
write('verified',verified)
write('reader-phases',phases)
for c in load(meta/'bench.json'):
    if not c.get('fault'):continue
    f=raw/(c['label']+'-0.proof')
    if c['label']=='contracted-fault50':
        assert contract and c['fault']==50 and not f.exists() and c['label'] not in digests
        rec=[x.split() for x in (raw/(c['label']+'.log')).read_text().splitlines() if x.startswith('replay ')]
        assert len(rec)==1 and rec[0][3:5]==['0','34']
        continue
    assert sha(f.read_bytes())==digests[c['label']]
    check(c['arm'],c['requests'][0],f,'regenerated '+c['label'],False)
assert len(paths)==54 and len(digests)==len(paths)+fault_count
bad=[t for t in checks if t['test'].startswith('regenerated')]
assert len(bad)==fault_count
units={(r['arm'],r['case']):r for r in verified}
refs=here.parents[1]/'results'
def rows(path):return list(csv.DictReader((refs/path).open()))
ctl={r['case']:r for r in rows('qwen3-row-cost/run85/verified.csv' if contract else 'qwen3-row-cost/run83/verified.csv') if r['arm']==base}
forecast={(r['case'],r['arm']):r for r in rows('qwen3-row-cost/'+trial+'-forecast.csv')}
assert len(ctl)==18 and len(forecast)==36
layout=[]
def prefix(arm,key):
    b=paths[arm,key].read_bytes()
    start=16 if kind(key)=='-pair' else 0
    r=units[arm,key]
    assert b[start:start+8]==('Q3cuda'+domain[arm]+('1' if not kind(key) else '2')).encode()
    return b[start:start+r['prefix']]
def layer(arm,key,lane,phase):
    a=[r['bytes'] for r in phases if r['arm']==arm and r['case']==key and r['lane']==lane and r['phase']==phase]
    assert len(a)==1
    return a[0]
for (key,arm),q in forecast.items():
    a=units[base,key];v=units[arm,key]
    assert a['sha256']==ctl[key]['sha256'] and a['predictions']==v['predictions'] and a['matches']==v['matches']
    n=a['sources'];r=a['targets'];padded=1<<max(4,(n-1).bit_length());lanes=int(q['lanes'])
    assert padded==int(q['n']) and lanes==1+(kind(key)=='-pair')
    prior=prefix(base,key);now=prefix(arm,key)
    assert prior[8:]==now[8:] and len(prior)==a['prefix']==v['prefix']
    delta_r=int(q['range_B']);delta_l=int(q['lookup_B'])
    delta_m=int(q.get('matrix_B',0))
    assert delta_r+delta_l+delta_m==v['first_app']-a['first_app']
    native=0
    for lane in range(1,lanes+1):
        for row in (z for z in phases if z['case']==key and z['arm']==arm and z['lane']==lane):
            name=row['phase']
            delta=row['bytes']-layer(base,key,lane,name)
            if name=='stacked_openings':native+=delta
            else:assert delta==dict(range_products=delta_r,weighted_lookup=delta_l,weight_reduction=delta_m).get(name,0),(key,lane,name,delta)
    predicted=a['bytes']+(delta_r+delta_l+delta_m)*lanes
    assert a['bytes']==int(q['original']) and predicted==int(q['predicted']) and predicted+native==v['bytes']
    layout.append(dict(arm=arm,case=key,sources=n,padded=padded,targets=r,lanes=lanes,
        prefix=len(prior),range_B=delta_r,lookup_B=delta_l,native_delta=native,saved=a['bytes']-v['bytes'],
        original=a['bytes'],predicted=predicted,new=v['bytes'],body_sha256=sha(now[8:])))
    if contract:layout[-1]['matrix_B']=delta_m
assert {u['padded'] for u in layout}=={1<<i for i in range(4,11)}
write(trial+'-layout',layout)
for arm in domain:
    d=paths[arm,'demo'].read_bytes()
    _,a,b=struct.unpack_from('<8sII',d)
    high=16384
    for label,pos in [('trace root',16+a-high-256),('counts',16+a-1),('first sum',16+a+1),
                      ('first opening',16+b-1),('second sum',16+b+1),('second opening',len(d)-1)]:
        check(arm,'demo',d[:pos]+bytes([d[pos]^1])+d[pos+1:],label,False)
    check(arm,'demo',d[:-1],'short',False)
    check(arm,'demo',d+b'\0','trailing',False)
    check(arm,'demo',d,'wrong input',False,req=request('mini'))
    check(arm,'mini',paths[arm,'mini'],'same shape substitution',False,'verify-pair',request('other'))
    check(arm,'demo',d[:16+b]+d[16+a:16+b],'duplicated lane',False)
    check(arm,'demo',d[16:16+b],'original downgrade',False,'check')
    for alt in domain:
        if alt!=arm:check(alt,'demo',d,'format from '+arm,False)
    for key in ('fresh','vfresh','basefresh'):
        blob=paths[arm,key].read_bytes()
        check(arm,key,blob[:-1]+bytes([blob[-1]^1]),'opening tail',False)
    for key in ('demo','shape129','shape513','vfresh','fresh'):
        blob=paths[arm,key].read_bytes()
        paired=kind(key)=='-pair'
        start=(16 if paired else 0)+units[arm,key]['prefix']
        for lane in range(1,2+paired):
            r=start+layer(arm,key,lane,'range_products')
            f=r+layer(arm,key,lane,'exact_scores')
            end=f+layer(arm,key,lane,'weighted_lookup')
            changes=[('range root',start),('range terminal',r-1),('lookup start',f),('lookup tail',end-1)]
            if contract and arm=='contracted':
                m=end+layer(arm,key,lane,'moments')
                assert layer(arm,key,lane,'weight_reduction')==13040
                changes.extend([('term curvature',m+16*32),('right factor',m+16*47),
                                ('column curvature',m+16*50),('physical tile',m+16*(78+726))])
            for label,pos in changes:
                check(arm,key,blob[:pos]+bytes([blob[pos]^1])+blob[pos+1:],f'{label} lane {lane}',False)
            start+=sum(z['bytes'] for z in phases if z['case']==key and z['arm']==arm and z['lane']==lane)-units[arm,key]['prefix']
        assert start==len(blob)
        for other in domain:
            if other!=arm and key!='demo':check(other,key,blob,'format from '+arm,False)
write('checked',checks)
print('distinct',len(paths),'checks',len(checks),'shapes',len(set(u['padded'] for u in layout)),flush=True)
