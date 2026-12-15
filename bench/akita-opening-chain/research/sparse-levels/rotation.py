"""Compare an unchanged dense run, large in-place folds and the two omitted levels."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import csv,re,sys,subprocess as sp
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'split-checks'))
import run,audit
root,build,profiles,expected,area,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
policies=['dense','overwrite','sparse']
v='w1g1-direct'
rows=[]
matches=[]
slots=[]
out.mkdir(parents=True,exist_ok=True)
assert len(list(expected.iterdir()))==13
for block in range(3):
    for order,policy in enumerate(policies[block:]+policies[:block],1):
        d=area/f'{block+1}-{order}-{policy}'
        key=dict(block=block+1,order=order,mode=policy)
        run.baseenv.update(AKITA_TWIN_RESTORE='large',AKITA_TREE_MEMORY=policy)
        if not (d/'results/compare.csv').is_file():
            run.prove(root,build,profiles,d,v,120)
        pub=d/'p1001/public'
        assert len(list(pub.iterdir()))==13
        for f in sorted(expected.iterdir()):
            b=(pub/f.name).read_bytes()
            assert f.read_bytes()==b,(d,f.name)
            matches.append(dict(**key,file=f.name,bytes=len(b),sha256=sha256(b).hexdigest()))
        del run.baseenv['AKITA_TREE_MEMORY'],run.baseenv['AKITA_TWIN_RESTORE']
        text=run.read(build/'check/run',pub,v,120).decode()
        assert 'public reciprocal ns ' in text
        log=(d/'p1001/infer.log').read_text()
        footprint=re.findall(r'^tree slots (\w+) (\d+) (\d+) (\d+) (\d+) (\d+)$',log,re.M)
        assert [r[0] for r in footprint]==['scalar','fraction']+['local']*7,(d,footprint)
        for i,(name,mode,n,count,capacity,size) in enumerate(footprint):
            mode,n,count,capacity,size=map(int,(mode,n,count,capacity,size))
            assert mode==policies.index(policy) and n*size==1<<30
            first=1 if name=='scalar' else 16
            want=n if name=='local' and mode==2 else 7*n//4 if name=='local' else (5*n//4 if mode==2 else 2*n)-2*first
            assert count==want and capacity==count,(d,name,count,capacity,want)
            slots.append(dict(**key,tree=name,index=max(i-2,0),bottom=n,slots=count,capacity=capacity,word_B=size,payload_B=count*size))
        a,b=re.findall(r'^fraction cut 4 cells (\d+) upper (\d+) units 7$',log,re.M)[0]
        record=audit.trial(d)
        assert int(record['packet_B'])==305381
        rows.append(dict(**key,files=13,packet_B=int(record['packet_B']),prover_s=float(record['prover_s']),
            online_ns=int(record['online_ns']),peak_B=int(record['prover_peak_B']),verifier_s=float(record['verifier_s']),
            ranges_ns=int(record['qa_ranges_ns']),fractions_ns=int(record['qa_fractions_ns']),
            cells_ns=int(a),upper_ns=int(b),after_cut_ns=int(record['qa_fractions_ns'])-int(a)-int(b)))
        print('same 13',policy,rows[-1]['peak_B'],flush=True)
for name,data in [('rotations',rows),('slots',slots),('matches',matches)]:audit.save(out,name,data)
sp.run([sys.executable,'-B',here.parent/'paired-memory/peaks.py',area,out],check=True)
summary=[]
for name in policies:
    group=[r for r in rows if r['mode']==name]
    assert sorted(r['order'] for r in group)==[1,2,3]
    summary.append(dict(mode=name,runs=len(group),**{k:median(r[k] for r in group) for k in list(rows[0])[4:]}))
    print(summary[-1])
audit.save(out,'medians',summary)
