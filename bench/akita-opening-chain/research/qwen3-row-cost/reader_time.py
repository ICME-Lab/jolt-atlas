"""Repeat verified full-history reads on a three-worker host. No GPU inference."""
from pathlib import Path
import csv,sys,json,subprocess as sp,os,hashlib
if not __debug__:raise RuntimeError('enable assertions')
stage,meta,plans,inputs,old,raw,out=map(Path,sys.argv[1:])
def load(p):return json.loads(p.read_bytes())
archived={(r['arm'],r['case']):r for r in csv.DictReader((out/'verified.csv').open())}
request=next(r['input'] for r in load(plans) if r['control']=='run66' and r['name']=='fresh')
pin=(inputs/'pin').read_text().strip()
samples=[]
labels=list(dict.fromkeys(k for k,v in archived))
for tape,op,repeats in [('vfresh','check-vectors',5),('basefresh','check',3),('fresh','check-pair',3)]:
    for sweep,order in enumerate([labels,labels[::-1]]):
        for arm in order:
            root,plan=(old,inputs) if arm=='control' else (raw,meta)
            file=next(f for c in load(plan/'bench.json') if c.get('arm','control')==arm
                      for i,k in enumerate(c['requests']) if k==tape
                      and (f:=root/(c['label']+'-'+str(i)+'.proof')).is_file())
            ref=archived[arm,tape]
            assert hashlib.sha256(file.read_bytes()).hexdigest()==ref['sha256']
            exe=stage/(arm+'.reader')
            run=sp.run([exe,op,inputs/'device.reg',pin,*([request,file]*repeats)],
                env=dict(os.environ,RAYON_NUM_THREADS='3'),timeout=150,capture_output=True,check=True)
            lines=run.stdout.splitlines()
            assert len(lines)==repeats
            for i,line in enumerate(lines):
                a=json.loads(line)
                assert a['report']['generated'] and a['report']['matches']==1001 and a['sources']==1024
                assert hashlib.sha256(b''.join(x.to_bytes(4,'little') for x in a['report']['predictions'])).hexdigest()==ref['predictions']
                r=dict(arm=arm,case=tape,sweep=sweep,index=i,ms=1000*a['seconds'])
                for rec in a['profile']:
                    name=rec['phase']
                    r[name]=r.get(name,0)+rec['seconds']*1000
                samples.append(r)
            print(tape,sweep,arm,round(r['ms'],2),flush=True)
with (out/'reader-replays.csv').open('w') as f:
    w=csv.DictWriter(f,samples[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(samples)
