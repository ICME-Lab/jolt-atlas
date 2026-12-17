"""Two new strict generations and an isolated edit at the final position."""
import csv, hashlib, json, struct, subprocess as sp, sys
from pathlib import Path

if not __debug__:raise RuntimeError("enable assertions")
reader,root,requests,grid=map(Path,sys.argv[1:5])
samples={name:requests/(name+'.json') for name in ('fresh','constant','last')}
samples.update(p1001=root.parent/'p1001.json',mini=root/'mini.json',other=root/'other.json',
               sample=root.parent/'996-151.json',demo=root/'demo.json')
def load(path):return json.loads(path.read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()

if len(sys.argv)==5:
    cases=load(grid)
    a=load(samples['fresh'])
    assert a['prompt']==load(samples['p1001'])['prompt']
    b=load(samples['constant'])
    assert b['prompt']==[1]*24
    for row in (a,b):
        assert len(row['prompt'])==24 and row['limit']==len(row['response'])==1001
        assert row['policy']=='greedy'
    a['response'][-1]=(a['response'][-1]+1)%151936
    samples['last'].write_text(json.dumps(a,separators=(',',':'))+'\n')
    for name in ('fresh','constant','last'):
        f=root/(name+'.ids')
        if not f.exists():sp.run([reader,'encode',samples[name],f],check=True)
        data=f.read_bytes()
        req=load(samples[name])
        assert struct.unpack('<1032I',data)==(24,1001,1001,0,0,0,*req['prompt'],*req['response'],0)
    bad=bytearray((root/'fresh.ids').read_bytes())
    struct.pack_into('<I',bad,len(bad)-8,151936)
    (root/'badlast.ids').write_bytes(bad)
    long=dict(label='large',shape=[1024,1001,1],method='split',
              requests=['p1001','fresh','constant','last','badlast','constant','fresh','p1001',
                        'fresh','p1001','constant','last'])
    (root/'bench.json').write_text(json.dumps([cases[4],cases[0],cases[1],long],indent=2)+'\n')
    sys.exit(0)

raw,verified,out=map(Path,sys.argv[5:8])
verified.mkdir(exist_ok=True,parents=True)
out.mkdir(exist_ok=True,parents=True)
pin=(root/'pin').read_text().strip()
reference={}
if len(sys.argv)==9:
    directory=Path(sys.argv[8])
    for line in (directory/'references.jsonl').read_text().splitlines():
        row=json.loads(line)
        name=row['name']
        reference[name]=row['report']
        samples[name]=directory/(name+'.json')
seen={}
table=[]
def run(name,op,tag,ok):
    proof=raw/(tag+'.proof')
    result=sp.run([reader,op,root/'device.reg',pin,samples[name],proof],
                  capture_output=True,text=True,timeout=90)
    assert result.returncode==int(not ok),(name,op,tag,result.returncode,result.stderr[-170:])
    if not ok:assert result.stderr.startswith('qwen3-proof: '),result.stderr
    table.append(dict(case=name,operation=op,packet=tag,accepted=int(ok),
                      reason=result.stderr.strip().removeprefix('qwen3-proof: ')))
    return result.stdout
for case in load(grid):
    for i,name in enumerate(case['requests']):
        if name.startswith('bad') or name in seen:continue
        tag=case['label']+'-'+str(i)
        seen[name]=tag
        strict=name in ('fresh','constant','sample','demo')
        if name in reference:strict=reference[name]['generated']
        actual=run(name,'check' if strict else 'verify',tag,True)
        data=json.loads(actual)
        report=data['report']
        assert report['generated']==strict
        if name in reference:assert report==reference[name],name
        if name in ('fresh','constant','last'):
            expected=load(requests/((name if strict else 'fresh')+'.infer'))['report']
            if not strict:
                expected.update(generated=False,matches=1000,first_difference=1000)
            assert expected==report,(name,report['matches'])
        if name=='p1001':
            assert report['matches']==976 and report['first_difference']==39
        if not strict:assert json.loads(run(name,'check',tag,False))['report']==report
        print(name,data['packet_bytes'],report['matches'],report['generated'],flush=True)
        (verified/(tag+'.json')).write_text(actual)
for request,packet in [('fresh','last'),('last','fresh'),('p1001','fresh'),('fresh','p1001'),
                       ('fresh','constant'),('constant','fresh')]:
    assert not run(request,'verify',seen[packet],False)

for name,rows in [('strict.csv',table),('inputs.csv',[
    dict(case=n,request_sha256=sha(f.read_bytes()),ids_sha256=sha((root/(n+'.ids')).read_bytes()))
    for n,f in samples.items() if n in ('fresh','constant','last','p1001')])]:
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
