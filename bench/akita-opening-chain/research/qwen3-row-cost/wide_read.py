"""I0635. Check both protocol paths and reconcile every byte of the joint range product."""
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
domain=dict(cover='l',wide='n')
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
assert len(paths)==36 and len(digests)==len(paths)+23
bad=[t for t in checks if t['test'].startswith('regenerated')]
assert len(bad)==23
assert 'readout norm' in bad[-1]['reason']
units={(r['arm'],r['case']):r for r in verified}
refs=here.parents[1]/'results'
def rows(path):return list(csv.DictReader((refs/path).open()))
ctl={r['case']:r for r in rows('qwen3-row-cost/run80/verified.csv') if r['arm']=='cover'}
gate={r['case']:int(r['new_gate']) for r in rows('qwen3-row-cost/run80/cover-layout.csv') if r['arm']=='cover'}
plan={r['case']:r for r in rows('qwen35-transfer/wide-merge.csv')}
scan={(r['case'],int(r['h']),r['arm']):r for r in rows('qwen35-transfer/wide-device.csv')}
assert len(ctl)==len(gate)==len(plan)==18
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
def inspect(data,r,k,row):
    ids=tuple(frozenset(struct.unpack_from('<I',data,r+(t*k+i)*12)[0] for i in range(k)) for t in range(r))
    steps=data[:r]
    assert sha(steps)==row['hash']
    at=r+12*r*k
    pos=neg=outsider=0
    for tile in range(149):
        total=struct.unpack_from('<I',data,at)[0];at+=4
        prev=-1
        for _ in range(total):
            index,d=struct.unpack_from('<Ib',data,at);at+=5
            t,j=divmod(index,1024)
            assert prev<index<1024*r and tile*1024+j<151936 and d!=0
            if d>0:pos+=1
            else:
                neg+=1
                if tile*1024+j not in ids[t]:at+=8;outsider+=1
            prev=index
    assert (pos,neg,outsider)==tuple(int(row[k]) for k in ('positive','edges','outsiders'))
    assert at==len(data)==r+12*r*k+149*4+int(row['list_B'])
for key,q in plan.items():
    a=units['cover',key];v=units['wide',key]
    assert a['sha256']==ctl[key]['sha256'] and a['bytes']==int(q['cover_B'])
    assert a['predictions']==v['predictions'] and a['matches']==v['matches']
    n=int(q['padded']);lanes=int(q['lanes']);r=v['targets']
    h=int(q['h']);wide=h==18
    assert n==1<<max(4,(v['sources']-1).bit_length()) and wide==(n>=256)
    ref=scan[key,16,'static'];w=scan[key,h,'extended' if wide else 'static']
    assert w['hash']==q['hash']
    k=int(ref['k'])
    prior=prefix('cover',key);now=prefix('wide',key)
    stop=layer('wide',key,1,'row_advice')
    start=stop-gate[key];starts[key]=start
    assert stop==layer('cover',key,1,'row_advice') and now[8:start-12*r]==prior[8:start-12*r] and now[start:stop]==prior[start:stop]
    la=layer('cover',key,1,'vocabulary');lv=layer('wide',key,1,'vocabulary')
    inspect(prior[stop:stop+la],r,k,ref)
    inspect(now[stop:stop+lv],r,k,w)
    assert now[stop+r:stop+r+12*r*k]==prior[stop+r:stop+r+12*r*k]
    assert la-lv==int(q['list_saving_B'])
    public=int(q['shared_B']);H=int(q['zero_upper'])
    if wide:
        assert struct.unpack('<9I',now[-36:])==(0,)*H+(262144,)*(9-H)
    else:assert prior[8:]==now[8:]
    assert v['prefix']-a['prefix']==public+lv-la
    pe=int(q['extra_planes']);per=int(q['app_per_lane_B'])
    assert v['first_app']-a['first_app']==per
    diff=dict(range_inputs=public,vocabulary=lv-la,range_products=4608 if wide else 0,trace_reduction=32*pe)
    native=0
    for lane in range(1,lanes+1):
        for row in (p for p in phases if p['case']==key and p['arm']=='wide' and p['lane']==lane):
            name=row['phase']
            delta=row['bytes']-layer('cover',key,lane,name)
            if name=='stacked_openings':native+=delta
            else:assert delta==diff.get(name,0),(key,lane,name,delta)
    assert int(q['predicted_B'])+native==v['bytes']==a['bytes']+public+lv-la+per*lanes+native
    layout.append(dict(case=key,sources=v['sources'],padded=n,targets=r,k=k,lanes=lanes,h=h,upper=H,
        old_list=ref['list_B'],new_list=w['list_B'],old_edges=ref['edges'],new_edges=w['edges'],
        shared_delta=v['prefix']-a['prefix'],per_lane=per,native_delta=native,saved=a['bytes']-v['bytes'],
        original=a['bytes'],predicted=q['predicted_B'],new=v['bytes'],step_digest=q['hash']))
assert {u['padded'] for u in layout}=={1<<i for i in range(4,11)}
write('wide-layout',layout)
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
for arm in domain:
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
for key in ('shape129','shape257','shape513','vfresh','fresh'):
    d=paths['wide',key].read_bytes()
    head=16 if kind(key)=='-pair' else 0
    lead=head+units['wide',key]['prefix']
    for why,entries in [('illegal key',[0]*8+[262145]),('unsorted',[0,2,1]+[262144]*6),('sentinel',[262144]*8+[1])]:
        check('wide',key,d[:lead-36]+struct.pack('<9I',*entries)+d[lead:],why,False)
        assert 'wide count order' in checks[-1]['reason']
    if key in ('shape129','shape257'):
        check('wide',key,d[:lead-36]+bytes(36)+d[lead:],'oversubscribed',False)
        assert 'wide count mass' in checks[-1]['reason']
    for lane in range(1,2 if not head else 3):
        after=(lead if lane==1 else 16+struct.unpack_from('<I',d,12)[0])+layer('wide',key,lane,'range_products')
        pos=after-16*(256+3*(16*8+120)+32)
        for why,i in [('slab root',pos+16*32),('last root',pos+16*255),('terminal',after-1)]:
            check('wide',key,d[:i]+bytes([d[i]^1])+d[i+1:],f'{why} lane {lane}',False)
    check('cover',key,d,'wide cross domain',False)
    check('wide',key,paths['cover',key],'cover cross domain',False)
write('checked',checks)
print('distinct',len(paths),'checks',len(checks),'shapes',len(set(u['padded'] for u in layout)),flush=True)
