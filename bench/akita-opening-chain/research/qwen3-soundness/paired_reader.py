"""Check accepted histories and the strict two-lane interface with a CPU reader."""
import csv, hashlib, json, os, struct, subprocess as sp, sys
from pathlib import Path
if not __debug__: raise RuntimeError('enable assertions')
exe,source,schedule,plan,inputs,raw,scratch,out=map(Path,sys.argv[1:])
scratch.mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True,parents=True)
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
def save(name,data):
    with (out/name).open('w') as h:
        w=csv.DictWriter(h,data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def sha(b):return hashlib.sha256(b).hexdigest()
pin=(inputs/'pin').read_text().strip()
assert pin==sha((inputs/'device.reg').read_bytes())
refs={r['case']:r for r in rows(source/'verified.csv')}
shapes={r['case']:r for r in rows(schedule/'reconciled.csv') if r['control']=='run66'}
requests={r['case']:r for r in rows(source/'inputs.csv')}
hist={r['name']:r for r in json.loads(plan.read_bytes()) if r['control']=='run66'}
checks=[]
def read(label,op,name,packet,ok=True,identity=pin,req=None):
    if isinstance(packet,bytes):
        f=scratch/'control.bin'
        f.write_bytes(packet)
        packet=f
    r=sp.run([exe,op,inputs/'device.reg',identity,req or hist[name]['input'],packet],
        capture_output=True,text=True,env=dict(os.environ,RAYON_NUM_THREADS='3'),timeout=90)
    assert r.returncode==int(not ok),(label,op,r.returncode,r.stderr[-255:])
    why=r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''
    why=why.removeprefix('qwen3-proof: ')
    assert ok or why
    checks.append(dict(test=label,case=name,operation=op,accepted=int(ok),reason=why))
    return json.loads(r.stdout) if ok else None

def frames(name,lane,b):
    pos=16*int(shapes[name]['app_fields'])+256
    parts=[]
    for i in range(3):
        n=struct.unpack_from('<I',b,pos)[0]
        assert 0<n<=1<<23 and pos+4+n<=len(b)
        parts.append((pos,n))
        native.append(dict(case=name,lane=lane,opening=i,body_B=n,offset_in_suffix=pos,
                           sha256=sha(b[pos+4:pos+4+n])))
        pos+=4+n
    assert pos==len(b)
    return parts

native=[]
pairs={}
allproofs={}
cases=json.loads((inputs/'bench.json').read_bytes())
for c in cases:
    for i,key in enumerate(c['requests']):
        f=raw/(c['label']+'-'+str(i)+'.proof')
        if not f.exists():continue
        assert key not in allproofs and not key.startswith('bad')
        allproofs[key]=f
        name='fresh' if key in ('vfresh','basefresh') else key
        profile={'vfresh':'-vectors','basefresh':''}.get(key,'-pair')
        ref=refs[name]
        encoded=scratch/(key+'.ids')
        if encoded.exists():encoded.unlink()
        sp.run([exe,'encode',hist[name]['input'],encoded],check=True,timeout=30)
        assert encoded.read_bytes()==(inputs/(key+'.ids')).read_bytes()
        if name in requests:
            assert sha(Path(hist[name]['input']).read_bytes())==requests[name]['request_sha256']
            assert sha(encoded.read_bytes())==requests[name]['ids_sha256']
        b=f.read_bytes()
        if not profile:assert sha(b)==ref['digest']
        if profile=='-pair':
            magic,lead,count=struct.unpack_from('<8sII',b)
            assert magic==b'Q3pair02' and lead==int(shapes[name]['lead'])
            a,u,v=b[16:16+lead],b[16+lead:16+count],b[16+count:]
            assert a[:8]==b'Q3cuda02' and a[8:]==Path(hist[name]['file']).read_bytes()[8:lead]
            assert u!=v
            x,y=frames(name,1,u),frames(name,2,v)
            assert all(native[-6+j]['sha256']!=native[-3+j]['sha256'] for j in range(3))
            pairs[name]=dict(case=name,packet_B=len(b),lead_B=len(a),first_B=len(u),second_B=len(v),
                             first_sha256=sha(a+u),second_sha256=sha(a+v))
            if name=='demo':tiny=(a,u,v,x,y)
        accepted=ref['generated']=='True'
        op=('check' if accepted else 'verify')+profile
        r=read('original',op,name,f)
        assert r['packet_bytes']==len(b) and r['pin']==ref['pin']==pin
        assert r['targets']==int(shapes[name]['targets'])
        report=r['report']
        ids=report['predictions']
        assert len(ids)==r['targets'] and sha(b''.join(struct.pack('<I',x) for x in ids))==ref['predictions_sha256']
        assert all(str(report[k])==ref[k] for k in ['matches','generated','boundary'])
        assert ('' if report['first_difference'] is None else str(report['first_difference']))==ref['first_difference']
        if not accepted:
            read('strict-mismatch','check'+profile,name,f,False)
            assert checks[-1]['reason'].startswith('response does not reproduce')
        (scratch/(f.stem+'.json')).write_text(json.dumps(r))
        print(key,len(b),r['report']['matches'],flush=True)
assert len(allproofs)==18 and set(pairs)==set(refs)
assert pairs['fresh']['first_sha256']==sha(allproofs['vfresh'].read_bytes())
save('packets.csv',list(pairs.values()))
save('native-frames.csv',native)

# Recompute the first standalone vector packet. The second lane cannot
# be detached, swapped or replayed as a first-lane proof.
a,u,v,x,y=tiny
def join(left=u,right=v,head=a,dl=0,df=0):
    return struct.pack('<8sII',b'Q3pair02',len(head)+dl,len(head)+len(left)+df)+head+left+right
def flip(b,i):
    return b[:i]+bytes([b[i]^1])+b[i+1:]
def reject(name,b):read(name,'check-pair','demo',b,False)
assert join()==allproofs['demo'].read_bytes()
read('first-only','check-vectors','demo',a+u)
read('second-only','check-vectors','demo',a+v,False)
read('pair-as-single','check-vectors','demo',join(),False)
read('pair-as-original','check','demo',join(),False)
read('vector-as-original','check','demo',a+u,False)
old=Path(hist['demo']['file'])
read('original-as-vector','check-vectors','demo',old,False)
read('original-as-pair','check-pair','demo',old,False)
read('wrong-pin','check-pair','demo',join(),False,'0'*64)
req=json.loads(Path(hist['demo']['input']).read_bytes())
req['response'][0]=(req['response'][0]+1)%151636
(scratch/'mismatch.json').write_text(json.dumps(req))
read('changed-statement','verify-pair','demo',join(),False,req=scratch/'mismatch.json')
for label,b in [('vector-as-pair',a+u),('duplicated-first',join(u,u)),
                ('duplicated-second',join(v,v)),('swapped',join(v,u)),
                ('unknown',flip(join(),0)),('lead-under',join(dl=-1)),('lead-over',join(dl=1)),
                ('first-under',join(df=-1)),('first-over',join(df=1)),('empty-second',join(right=b'')),
                ('short',join()[:-1]),('trailing',join()+b'\0'),('shared-byte',join(head=flip(a,len(a)-1))),
                ('first-field',join(left=flip(u,0))),('second-field',join(right=flip(v,0)))]:
    reject(label,b)
for i in range(3):
    reject(f'first-opening-{i}',join(left=flip(u,x[i][0]+4+x[i][1]//2)))
    reject(f'second-opening-{i}',join(right=flip(v,y[i][0]+4+y[i][1]//2)))
save('checks.csv',checks)
print('reader calls',len(checks),'rejections',sum(1-r['accepted'] for r in checks))
