"""Record the challenge schedule of accepted packets using temporary reader copies."""
from pathlib import Path
import sys,csv,json,subprocess as sp,hashlib,os,gzip
if not __debug__:raise RuntimeError('enable checks')
app,meta,plans,inputs,old,raw,scratch,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
scratch.mkdir(parents=True,exist_ok=True)
here=Path(__file__).resolve().parent
refs=list(csv.DictReader((out/'verified.csv').open()))
requests={r['name']:Path(r['input']).resolve() for r in json.loads(plans.read_bytes()) if r['control']=='run66'}
pin=(inputs/'pin').read_text().strip()
def index(plan,root):
    for c in json.loads((plan/'bench.json').read_bytes()):
        if c.get('fault'):continue
        for i,k in enumerate(c['requests']):
            p=root/(c['label']+'-'+str(i)+'.proof')
            if p.exists():yield (c.get('arm','control'),k),p
paths=dict(index(inputs,old))
paths.update(index(meta,raw))
os.environ.update(RAYON_NUM_THREADS='3',CARGO_BUILD_JOBS='3')
pricing=any(r['arm']=='price' for r in refs)
hidden=pricing or any(r['arm']=='hidden' for r in refs)
cover=hidden or any(r['arm']=='eight' for r in refs)
layers=['center','interval','factored'] if cover else [] if any(r["arm"]=="control" for r in refs) else ["center","interval"]
if hidden:layers+=['final','box']
if any(r['arm']=='slack' for r in refs):layers.append('four')
if pricing:layers.append('hidden')
if any(r['arm']=='counts' for r in refs):
    hidden=True
    layers=['center','interval','factored','final','box','four','hidden','slack','price']
if any(r['arm']=='tree' for r in refs):layers.append('gaps')
if any(r['arm']=='wide' for r in refs):
    hidden=True
    layers=['center','interval','factored','final','box','four','hidden','slack','price','gaps','counts']
if any(r['arm']=='stride' for r in refs):layers.append('cover')
if any(r['arm']=='joined' for r in refs):
    hidden=True
    layers=['center','interval','factored','final','box','four','hidden','slack','price','gaps','counts','cover','wide']
if any(r['arm']=='contracted' for r in refs):layers+=['stride','packed']
for arm in dict.fromkeys(r['arm'] for r in refs):
    if arm!='control':layers.append(arm)
    dest=scratch/arm
    if not dest.is_dir():
        sp.run([sys.executable,'-B',here/'stage.py',app,dest,*([*layers[:6],'cached','projective',*layers[6:]] if hidden else [*layers,*(['cached','projective'] if cover else [])])],check=True)
        p=dest/'src/wire.rs'
        a=p.read_text()
        marker='    pub fn draw(&mut self, n: usize) -> Vec<E> {'
        assert a.count(marker)==1
        p.write_text(a.replace(marker,marker+'\n        eprintln!("challenge {} {} {}",self.cursor,self.cursor-self.absorbed,n);'))
    # Shared Cargo target and identically named local packages require a fresh source timestamp.
    (dest/'src/lib.rs').touch()
    sp.run(['cargo','+1.99.1','build','--locked','--release','--bin','qwen3-proof'],cwd=dest,check=True)
    exe=Path(os.environ['CARGO_TARGET_DIR'])/'release/qwen3-proof'
    for ref in refs:
        if ref['arm']!=arm:continue
        key=ref['case']
        p=paths[arm,key]
        assert hashlib.sha256(p.read_bytes()).hexdigest()==ref['sha256']
        op={'basefresh':'check','vfresh':'check-vectors'}.get(key,'check-pair')
        if ref["generated"]=="False":op=op.replace("check","verify")
        req=requests['fresh' if key in ('basefresh','vfresh') else key]
        r=sp.run([exe,op,inputs/'device.reg',pin,req,p],capture_output=True)
        assert r.returncode==0,(arm,key,r.stderr[-200:])
        ids=json.loads(r.stdout)['report']['predictions']
        assert hashlib.sha256(b''.join(x.to_bytes(4,'little') for x in ids)).hexdigest()==ref['predictions']
        draws=[l[10:] for l in r.stderr.splitlines() if l.startswith(b'challenge ')]
        print(arm,key,len(draws),flush=True)
        (scratch/(arm+'-'+key+'.gz')).write_bytes(gzip.compress(b'\n'.join(draws)+b'\n',mtime=0))
