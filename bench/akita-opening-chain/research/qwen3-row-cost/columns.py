"""Hoist an invariant sum in separate readers. Use the exact previously verified bytes."""
from pathlib import Path
import sys,os,csv,hashlib,subprocess as sp,json,statistics
if not __debug__:raise RuntimeError('enable assertions')
app,stage,meta,plans,inputs,old,raw,out=map(lambda s:Path(s).resolve(),sys.argv[1:9])
terminal=sys.argv[9:]==['terminal']
b=Path(__file__).resolve().parent
work=stage/('terminal' if terminal else 'invariant')
work.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader((p/'verified.csv').open()))
def save(name,records):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,records[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
os.environ.update(RAYON_NUM_THREADS='3',CARGO_BUILD_JOBS='3')
pin=(inputs/'pin').read_text().strip()
requests={r['name']:Path(r['input']) for r in json.loads(plans.read_bytes()) if r['control']=='run66'}
def index(plan,root):
    for c in json.loads((plan/'bench.json').read_bytes()):
        if c.get('fault'):continue
        for i,k in enumerate(c['requests']):
            p=root/(c['label']+'-'+str(i)+'.proof')
            if p.exists():yield (c.get('arm','control'),k),p
paths=dict(index(inputs,old))
paths.update(index(meta,raw))
refs={(r['arm'],r['case']):r for r in read(out.parent/'run70')+read(out)}
arms=['control','factored','final']
before,after=('cached','projective') if terminal else ('original','cached')
for arm in arms:
    dest=work/arm
    if (work/(arm+'.reader')).is_file():continue
    patches=['center','interval','factored','final'][:{'control':0,'factored':3,'final':4}[arm]]
    sp.run([sys.executable,'-B',b/'stage.py',app,dest,*patches,'cached',*(['projective'] if terminal else [])],check=True)
    (dest/'src/lib.rs').touch()
    for args in [['fmt','--all'],['build','--locked','--release','--bin','qwen3-proof']]:
        sp.run(['cargo','+1.99.1',*args],cwd=dest,check=True)
    exe=Path(os.environ['CARGO_TARGET_DIR'])/'release/qwen3-proof'
    sp.run(['cp',exe,work/(arm+'.reader')],check=True)
def verify(arm,key,mode,repeats):
    ref=refs[arm,key]
    packet=paths[arm,key]
    assert hashlib.sha256(packet.read_bytes()).hexdigest()==ref['sha256']
    prior=stage/'invariant' if terminal else stage
    exe=(work if mode==after else prior)/(arm+'.reader')
    op=('check' if ref['generated']=='True' else 'verify')+{'vfresh':'-vectors','basefresh':''}.get(key,'-pair')
    req=requests['fresh' if key in ('vfresh','basefresh') else key]
    result=sp.run([exe,op,inputs/'device.reg',pin,*([req,packet]*repeats)],capture_output=True,check=True)
    assert len(result.stdout.splitlines())==repeats
    for i,line in enumerate(result.stdout.splitlines()):
        a=json.loads(line)
        ids=a['report']['predictions']
        assert a['pin']==pin and a['packet_bytes']==int(ref['bytes'])
        assert hashlib.sha256(b''.join(x.to_bytes(4,'little') for x in ids)).hexdigest()==ref['predictions']
        assert str(a['report']['generated'])==ref['generated'] and int(ref['matches'])==a['report']['matches']
        yield i,a
for arm in arms:
    for aa,k in paths:
        if aa==arm and (arm,k) in refs:
            assert len(list(verify(arm,k,after,1)))==1
rows=[]; medians=[]
order=[(a,c) for a in arms for c in (before,after)]
for key,repeats in [('vfresh',5),('fresh',3),('basefresh',3)]:
    for sweep,sequence in enumerate([order,order[::-1]]):
        for arm,mode in sequence:
            for i,a in verify(arm,key,mode,repeats):
                row=dict(arm=arm,case=key,mode=mode,sweep=sweep,index=i,ms=1000*a['seconds'])
                for r in a['profile']:
                    phase=r['phase']
                    row[phase]=row.get(phase,0)+1000*r['seconds']
                rows.append(row)
    for arm,mode in order:
        items=[r for r in rows if r['arm']==arm and r['case']==key and r['mode']==mode and r['index']>0]
        med=dict(arm=arm,case=key,mode=mode,kept=len(items))
        for header in list(items[0])[5:]:
            med[header]=statistics.median(r[header] for r in items)
        medians.append(med)
        print(arm,key,mode,len(items),round(med['ms'],2),round(med['weighted_lookup' if terminal else 'moments'],2),flush=True)
stem='terminal' if terminal else 'column'
save(stem+'-samples',rows)
save(stem+'-medians',medians)
