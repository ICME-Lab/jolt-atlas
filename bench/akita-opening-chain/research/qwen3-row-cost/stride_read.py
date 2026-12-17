"""I0636. Check both paths and reconstruct the old and hidden direction bytes."""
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
domain=dict(wide='n',stride='o')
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
assert len(paths)==36 and len(digests)==len(paths)+30
bad=[t for t in checks if t['test'].startswith('regenerated')]
assert len(bad)==30
assert 'readout norm' in bad[22]['reason']
units={(r['arm'],r['case']):r for r in verified}
refs=here.parents[1]/'results'
def rows(path):return list(csv.DictReader((refs/path).open()))
ctl={r['case']:r for r in rows('qwen3-row-cost/run81/verified.csv') if r['arm']=='wide'}
gate={r['case']:int(r['new_gate']) for r in rows('qwen3-row-cost/run80/cover-layout.csv') if r['arm']=='cover'}
plan={r['case']:r for r in rows('qwen3-packet/stride-cases.csv') if r['mode']=='affine6'}
def numbers(r):return {k:int(v) for k,v in r.items() if k!='mode'}
bands={int(r['label']):numbers(r) for r in rows('qwen3-packet/stride-bands.csv') if r['mode']=='affine6'}
assert len(ctl)==len(gate)==len(plan)==18 and set(bands)==set(range(64,256))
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
where={}
# Reconstruct both directories from independently authenticated full moments.
sys.path.insert(0,str(here.parent/'qwen3-packet'))
from disclosure import cases
B=65536
for key,data,req,record in cases(old,inputs,reader):
    q=plan[key];a=units['wide',key];v=units['stride',key]
    assert a['sha256']==ctl[key]['sha256'] and a['predictions']==v['predictions'] and a['matches']==v['matches']
    n=a['sources'];r=a['targets'];padded=1<<max(4,(n-1).bit_length());lanes=int(q['lanes'])
    assert n==sum(struct.unpack_from('<II',req))-1
    olddir=bytearray();newdir=bytearray()
    i=9+16*(lanes==2)
    hidden=0;points={};jumps=0;lost=0
    for stage_id in range(57):
        R=8192 if stage_id&1 else 32768
        for _ in range(n):
            d,N,C,jump=struct.unpack_from('<QIqB',data,i)
            k=((d-1)//B).bit_length()
            q0=(1<<k)-1
            c=(d-B)//q0 if k else 1
            assert B+q0*c==d
            i+=21
            extra=b''
            if jump:
                extra=bytes([jump])+data[i:i+8+3*jump]
                jumps+=1
                i+=8+3*jump
            label=k+(32 if jump else 0)
            low=struct.pack('<H',c-1)
            olddir+=low+bytes([label])+extra
            h=None
            if 1<=k<=16 and not jump:
                for part in range(6):
                    line=bands[63+k+16*(c&1)+32*part]
                    if line['low']<=c<=line['high']:
                        p=line['P']-line['r']*c;g=line['G']-line['v']*c
                        V=d*(R*R-N)-2*C-p
                        W=(d+q0)*N+2*C-(d-q0)*R*R+g
                        if min(V,W)>=0:h=line['label']
                        else:lost+=1
                        break
            at=9+len(newdir)
            if h is not None:
                assert not extra
                points.setdefault('short',at)
                newdir.append(h);hidden+=1
            else:
                points.setdefault('explicit',at)
                newdir+=bytes([label])+low+extra
            if k>16:
                high=np.frombuffer(data,np.uint8,1024,i)
                assert int(high.max())<1<<(k-16)
                olddir+=data[i:i+1024];i+=1024
                points.setdefault('plane',9+len(newdir))
                for bit in range(k-16):newdir+=np.packbits((high>>bit)&1,bitorder='little').tobytes()
    where[key]=points
    prior=prefix('wide',key);now=prefix('stride',key)
    assert hidden==int(q['hidden']) and lost==int(q['either'])
    assert len(olddir)==int(q['old_B']) and len(newdir)==int(q['packed_B'])
    assert olddir==prior[9:9+len(olddir)] and newdir==now[9:9+len(newdir)],key
    for arm in domain:starts[arm,key]=layer(arm,key,1,'row_advice')-gate[key]
    assert prior[8]==now[8]
    stop=layer('wide',key,1,'row_advice')+layer('wide',key,1,'vocabulary')
    assert prior[9+len(olddir):stop]==now[9+len(newdir):stop+len(newdir)-len(olddir)]
    shared=len(newdir)-len(olddir)
    assert shared==v['prefix']-a['prefix']
    per=int(q['app_lane_B'])
    assert per==16*(2*(6+padded.bit_length()-1)+3)==v['first_app']-a['first_app']
    native=0
    for lane in range(1,lanes+1):
        for row in (z for z in phases if z['case']==key and z['arm']=='stride' and z['lane']==lane):
            name=row['phase']
            delta=row['bytes']-layer('wide',key,lane,name)
            if name=='stacked_openings':native+=delta
            else:assert delta==dict(row_advice=shared,trace_reduction=per).get(name,0),(key,lane,name,delta)
    predicted=a['bytes']+shared+per*lanes
    assert predicted+native==v['bytes']
    layout.append(dict(case=key,sources=n,padded=padded,targets=r,lanes=lanes,hidden=hidden,loss=lost,
        explicit=n*57-hidden,jumps=jumps,old_dir=len(olddir),new_dir=len(newdir),packing=int(q['packing']),
        shared_delta=shared,per_lane=per,native_delta=native,saved=a['bytes']-v['bytes'],
        original=a['bytes'],predicted=predicted,new=v['bytes'],directory_sha256=sha(newdir)))
assert {u['padded'] for u in layout}=={1<<i for i in range(4,11)}
write('stride-layout',layout)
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
    p=16+starts[arm,'demo']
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
for key in ('demo','mini','shape129','shape513','vfresh','fresh'):
    d=paths['stride',key].read_bytes()
    head=16 if kind(key)=='-pair' else 0
    lead=head+units['stride',key]['prefix']
    for label,pos in where[key].items():
        pos+=head
        check('stride',key,d[:pos]+bytes([d[pos]^1])+d[pos+1:],'changed '+label,False)
    pos=head+where[key]['explicit']
    check('stride',key,d[:pos]+bytes([31])+d[pos+1:],'unregistered band',False)
    assert 'direction label' in checks[-1]['reason']
    for lane in range(1,2 if not head else 3):
        start=lead if lane==1 else 16+struct.unpack_from('<I',d,12)[0]
        start+=sum(layer('stride',key,lane,k) for k in ['range_products','exact_scores','weighted_lookup','moments','weight_reduction'])
        end=start+int(plan[key]['app_lane_B'])
        for label,pos in [('stride claim',start),('first coefficient',start+16),('index',end-32),('combined',end-16)]:
            check('stride',key,d[:pos]+bytes([d[pos]^1])+d[pos+1:],f'{label} lane {lane}',False)
    check('wide',key,d,'stride cross domain',False)
    check('stride',key,paths['wide',key],'wide cross domain',False)
write('checked',checks)
print('distinct',len(paths),'checks',len(checks),'shapes',len(set(u['padded'] for u in layout)),flush=True)
