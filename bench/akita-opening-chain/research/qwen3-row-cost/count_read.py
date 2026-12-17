"""I0626. Verify both clean programs. Check count bytes independently from j histograms."""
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
domain=dict(gaps='j',counts='k')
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
assert len(paths)==36 and len(digests)==len(paths)+16
assert len([c for c in checks if c['test'].startswith('regenerated')])==16
units={(r['arm'],r['case']):r for r in verified}
ref78={r['case']:r for r in csv.DictReader((out.parent/'run78/verified.csv').open()) if r['arm']=='gaps'}
assert len(ref78)==18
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
for key,ref in ref78.items():
    a,b=units['gaps',key],units['counts',key]
    assert a['sha256']==ref['sha256'],key
    assert a['predictions']==b['predictions'] and a['matches']==b['matches']
    n=1<<max(4,(a['sources']-1).bit_length())
    digits=min(32,n//2)
    r=digits.bit_length()
    planes=65536*digits//(1024*n)
    assert planes<=32 and planes*1024*n==65536*digits
    oldlead,newlead=prefix('gaps',key),prefix('counts',key)
    tail=16384 if n<64 else 0
    assert a['prefix']-b['prefix']==262144-tail
    assert oldlead[8:-262400]==newlead[8:len(newlead)-256-tail]
    counts=np.frombuffer(oldlead[-262144:],'<u4').astype('u8')
    total=1024*n*(960 if n==1024 else 1024)
    assert int(counts.sum())==total
    high=counts>>digits
    H=int(high.sum())<<digits
    D=65536*((1<<digits)-1)+H
    assert H<=total<=D<2**48
    assert sum((int(x)&((1<<digits)-1)).bit_count() for x in counts)>0 or H==total
    if tail:
        expected=np.zeros(131072,'u1')
        expected[np.arange(65536,dtype='u8')+np.cumsum(high)]=1
        assert np.packbits(expected,bitorder='little').tobytes()==newlead[-tail:]
    else:assert not H
    forest=16*(2*digits+3*(16*r+120)+32)
    trace=32*planes
    assert b['first_app']-a['first_app']==forest+trace
    lanes=2 if kind(key)=='-pair' else 1
    native=0
    for lane in range(1,lanes+1):
        def change(name):return layer('counts',key,lane,name)-layer('gaps',key,lane,name)
        assert change('range_inputs')==tail-262144
        assert change('range_products')==forest and change('trace_reduction')==trace
        native+=change('stacked_openings')
    assert b['bytes']-a['bytes']==tail-262144+(forest+trace)*lanes+native
    layout.append(dict(case=key,sources=a['sources'],padded=n,lanes=lanes,digits=digits,planes=planes,
        total=total,max_count=int(counts.max()),high_mass=H,degree=D,dummies=D-total,bitmap=tail,
        table_per_lane=forest,trace_per_lane=trace,native_delta=native,
        saved=a['bytes']-b['bytes'],original=a['bytes'],new=b['bytes'],count_hash=sha(oldlead[-262144:])))
assert {u['padded'] for u in layout}=={1<<i for i in range(4,11)}
write('count-layout',layout)
for arm in domain:
    d=paths[arm,'demo'].read_bytes()
    _,a,b=struct.unpack_from('<8sII',d)
    high=262144 if arm=='gaps' else 16384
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
# Independent checks of offsets at the first table root and last child.
for key in ('demo','shape17','shape33','vfresh'):
    b=paths['counts',key].read_bytes()
    r=next(u for u in layout if u['case']==key)
    base=units['counts',key]['prefix']+(16 if r['lanes']==2 else 0)
    stop=base+layer('counts',key,1,'range_products')
    for label,pos in [('count root',stop-r['table_per_lane']),('count child',stop-1)]:
        check('counts',key,b[:pos]+bytes([b[pos]^1])+b[pos+1:],label,False)
write('checked',checks)
print('distinct',len(paths),'checks',len(checks),'shapes',len(set(u['padded'] for u in layout)),flush=True)
