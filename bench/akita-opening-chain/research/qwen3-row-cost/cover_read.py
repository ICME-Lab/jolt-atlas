"""I0630 and I0631. Check the public Gate covers, exact control hashes and all returned packets."""
from pathlib import Path
import csv,json,sys,hashlib,os,subprocess as sp,struct
import numpy as np
if not __debug__:raise RuntimeError('enable checks')
stage,meta,plans,inputs,old,raw,scratch,out=map(Path,sys.argv[1:])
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
domain=dict(counts='k',cover='l',tree='m')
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
    assert sha(f.read_bytes())==digests[c['label']]
    check(c['arm'],c['requests'][0],f,'regenerated '+c['label'],False)
assert len(paths)==54 and len(digests)==len(paths)+20
bad=[c for c in checks if c['test'].startswith('regenerated')]
assert len(bad)==20
for c,expect in zip(bad[-4:],('key','weight','fraction','key'),strict=True):
    assert 'public Gate '+expect in c['reason'],c
units={(r['arm'],r['case']):r for r in verified}
ref79={r['case']:r for r in csv.DictReader((out.parent/'run79/verified.csv').open()) if r['arm']=='counts'}
assert len(ref79)==18
sys.path.insert(0,str(here.parent/'qwen3-packet'))
from gaps import decode,ranks,pack
from cover_blocks import checks as verify_cover
def prior(name):
    return list(csv.DictReader((here.parents[1]/'results/qwen3-packet'/(name+'.csv')).open()))
old_wire={r['case']:r for r in prior('gate-gaps')}
forecast={r['case']:r for r in prior('cover-prices') if r['policy']=='blocks'}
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
starts={}
for key,ref in ref79.items():
    k=units['counts',key]
    assert k['sha256']==ref['sha256'],key
    n=1<<max(4,(k['sources']-1).bit_length())
    lanes=2 if kind(key)=='-pair' else 1
    oldlead=prefix('counts',key)
    stop=layer('counts',key,1,'row_advice')
    at=stop-int(old_wire[key]['group32'])
    tail=oldlead[at:stop]
    assert sha(tail)==old_wire[key]['sha256']
    c=1<<min(21,n.bit_length()+12)
    x=decode(tail,c)
    assert pack(x,c)==tail
    rank=ranks(x,c)
    def slots(j):
        a=np.unique(rank>>j)
        return (len(a)<<j)-((1<<j)-1 if len(a) and x[-1]==1<<30 else 0)
    cap=(25<<18)-(1<<17)-2*c
    j=max(i for i in range(18) if slots(i)<=cap) if len(x) else 0
    q=np.unique(rank>>j)
    digest=verify_cover(x,c,j,q)
    starts[key]=at
    assert digest==forecast[key]['sha256'] and slots(j)==int(forecast[key]['expanded'])
    for arm in ('cover','tree'):
        a=units[arm,key]
        assert a['predictions']==k['predictions'] and a['matches']==k['matches']
        lead=prefix(arm,key)
        end=layer(arm,key,1,'row_advice')
        data=lead[at:end]
        assert sha(data)==digest and len(data)==int(forecast[key]['wire'])
        assert struct.unpack_from('<I',data)[0]==((j<<27)|((c>>17)<<22)|len(q))
        assert lead[8:at]==oldlead[8:at] and lead[end:]==oldlead[stop:]
        assert k['prefix']-a['prefix']==len(tail)-len(data)
        per=14784 if arm=='tree' else 0
        assert a['first_app']-k['first_app']==per
        native=0
        for lane in range(1,lanes+1):
            for row in (t for t in phases if t['arm']==arm and t['case']==key and t['lane']==lane):
                name=row['phase']
                delta=row['bytes']-layer('counts',key,lane,name)
                if name=='stacked_openings':native+=delta
                else:assert delta=={'row_advice':len(data)-len(tail),'weighted_lookup':per}.get(name,0)
        assert a['bytes']-k['bytes']==len(data)-len(tail)+lanes*per+native
        layout.append(dict(arm=arm,case=key,sources=a['sources'],padded=n,lanes=lanes,core=c,entries=len(x),
            shift=j,blocks=len(q),expanded=slots(j),holes=slots(j)-len(x),old_gate=len(tail),new_gate=len(data),
            per_lane=per,native_delta=native,saved=k['bytes']-a['bytes'],original=k['bytes'],new=a['bytes'],sha256=digest))
assert {u['padded'] for u in layout}=={1<<i for i in range(4,11)}
write('cover-layout',layout)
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
for arm in ('cover','tree'):
    d=paths[arm,'demo'].read_bytes()
    p=16+starts['demo']
    header=struct.unpack_from('<I',d,p)[0]
    for name,v in [('core',header^(1<<22)),('exponent',header|(31<<27)),
                   ('empty',header&~((1<<22)-1)),('capacity',header|(1<<21))]:
        check(arm,'demo',d[:p]+struct.pack('<I',v)+d[p+4:],name,False)
        assert 'Gate cover header' in checks[-1]['reason']
    check(arm,'demo',d[:p+4]+bytes([32])+d[p+5:],'width',False)
    assert 'Gate width' in checks[-1]['reason']
    assert d[p+4]>=1
    last=p+5+4*(d[p+4]-1)
    check(arm,'demo',d[:last]+bytes(4)+d[last+4:],'leading',False)
    assert 'Gate leading zero' in checks[-1]['reason']
    check(arm,'demo',d[:p+5]+bytes([d[p+5]^1])+d[p+6:],'changed block',False)
for key in ('demo','shape33','vfresh','fresh'):
    d=paths['tree',key].read_bytes()
    def before(lane):
        return 0 if kind(key)!='-pair' else 16+(0 if lane==1 else struct.unpack_from('<I',d,12)[0])
    for lane in range(1,3 if kind(key)=='-pair' else 2):
        after=before(lane)+sum(layer('tree',key,lane,f) for f in ('range_products','exact_scores','weighted_lookup'))
        if lane==1:after+=units['tree',key]['prefix']
        for why,pos in [('claims',after-14784-16*249),('root',after-14784),('leaf',after-1)]:
            check('tree',key,d[:pos]+bytes([d[pos]^1])+d[pos+1:],f'public {why} lane {lane}',False)
write('checked',checks)
print('distinct',len(paths),'checks',len(checks),'shapes',len(set(u['padded'] for u in layout)),flush=True)
