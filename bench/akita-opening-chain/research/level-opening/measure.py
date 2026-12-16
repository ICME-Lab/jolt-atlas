"""Run isolated processes in alternating order after calibration."""
from pathlib import Path
import sys,os,subprocess,csv,hashlib,shutil
here=Path(__file__).resolve().parent
r=here.parents[1]/'results'
p=Path(sys.argv[1]).resolve()
exe=Path(sys.argv[2]).resolve()
src=Path(sys.argv[3]).resolve()
dest=r/'level-opening'
env=dict(os.environ,RAYON_NUM_THREADS='4',RUST_MIN_STACK='67108864',VECLIB_MAXIMUM_THREADS='1',
         OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
arms=['three10-22','square5-24','split10-22','plain16-22']
os.chdir(p)
pins={s.split()[1]:s.split()[0] for s in (r/'level-model/roots.sha256').read_text().splitlines()}
for name in arms:
    f=name+'.akita'
    data=(src/f).read_bytes()
    assert hashlib.sha256(data).hexdigest()==pins[f]
    Path(f).write_bytes(data)
env.pop("LEVEL_AUDIT",None)
audit=sys.argv[4]=='audit'
if audit:env['LEVEL_AUDIT']='1'
if sys.argv[4]=='prepare':
    subprocess.run([sys.executable,'-B',str(here/'weights.py'),sys.argv[5],str(p)],env=env,check=True)
    subprocess.run([exe,'gold'],env=env,check=True)
    for f in ['pin','answers']:
        print(f,hashlib.sha256(Path(f).read_bytes()).hexdigest())
    sys.exit()
header='arm,trial,setup,read,prepare,registration,project,reduction,open,verify,warm,anchor_bytes,side_bytes,reduction_bytes,pcs_bytes,bytes,z,target,vk'.split(',')
def run(name):
    cmd=['/usr/bin/time','-l',str(exe),name]
    a=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if a.returncode:
        print(a.stdout,a.stderr)
        a.check_returncode()
    rss=int(next(s for s in a.stderr.splitlines() if 'maximum resident set size' in s).split()[0])
    results=[dict(zip(header,row,strict=True),rss=rss) for row in csv.reader(a.stdout.splitlines())]
    assert len(results)==(8 if audit else 4) and all(x['arm']==name for x in results)
    assert len(set(x['vk'] for x in results))==1
    print(name,rss,[round(float(b['warm']),4) for b in results],flush=True)
    return results
if audit:
    checks=[]
    for a in sys.argv[5:] or arms:
        for row in run(a):
            checks.append({k:row[k] for k in ('arm','trial','z','target','vk','reduction_bytes','pcs_bytes','bytes')})
    if len(checks)==32:
        for t in range(8):
            assert len({(x['z'],x['target']) for x in checks if int(x['trial'])==t and (not t or x['arm']!=arms[-1])})==1
        with (dest/'checks.csv').open('w') as f:
            d=csv.DictWriter(f,checks[0].keys(),lineterminator='\n')
            d.writeheader();d.writerows(checks)
    sys.exit()
assert sys.argv[4]=='measure'
rows=[]
for j,seq in enumerate([arms,arms[::-1],arms[2:]+arms[:2],(arms[2:]+arms[:2])[::-1]]):
    for a in seq:
        for x in run(a):
            rows.append(dict(repeat=j,**x))
        with (dest/'trials.csv').open('w') as f:
            d=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
            d.writeheader();d.writerows(rows)
for a in arms:assert len({x['vk'] for x in rows if x['arm']==a})==1
for t in range(4):
    assert len({(x['z'],x['target']) for x in rows if int(x['trial'])==t and (not t or x['arm']!=arms[-1])})==1
for f in ['pin','answers']:shutil.copy(f,dest/f)
