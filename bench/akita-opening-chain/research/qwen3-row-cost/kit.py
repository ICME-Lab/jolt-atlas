"""Package a staged device author and the matching public example only."""
from pathlib import Path
import csv,gzip,hashlib,io,json,subprocess as sp,sys,tarfile,tempfile
if not __debug__:raise RuntimeError('enable assertions')
here=Path(__file__).resolve().parent
root=here.parents[3]
app=root/'qwen3-proof'
arm=sys.argv[6] if len(sys.argv)==7 else 'gaps'
assert len(sys.argv) in (6,7) and arm in ('counts','gaps','cover','tree','wide','stride','packed','joined','weighted','contracted','joint')
counts=arm!='gaps'
wide=arm in ('cover','tree','wide','stride','packed','joined','weighted','contracted')
kit={'counts':'counts','gaps':'compact','cover':'gate','tree':'tree','wide':'wide','stride':'stride','packed':'packed','joined':'joined','weighted':'weighted','contracted':'contracted','joint':'axes'}[arm]
receipts=here.parents[1]/'results/qwen3-row-cost'/('run86' if arm in ('weighted','contracted') else 'run85' if arm in ('packed','joined') else 'run83' if arm=='stride' else 'run81' if arm=='wide' else 'run80' if wide else 'run79' if counts else 'run78')
joined=here.parent/'qwen3-joined'
if arm=='joint':receipts=here.parents[1]/'results/qwen3-joined/run88'
history,reg,raw,reader,dest=map(lambda x:Path(x).resolve(),sys.argv[1:6])
def sha(data):return hashlib.sha256(data).hexdigest()
pin='230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c'
assert sha(reg.read_bytes())==pin
assert sha(history.read_bytes())=='2cb5ffd04633066525d4d11931adcc1bd304054a32ebfcbc660fbbd7cbd662f1'
checks={k:v for v,k in map(str.split,(receipts/'inputs.sha256').read_text().splitlines())}
packets={r['case']:r['sha256'] for r in csv.DictReader((receipts/'verified.csv').open()) if r['arm']==arm}
files={}
def add(name,data,mode=0o644):
    assert name not in files and not name.startswith('/') and '..' not in Path(name).parts
    files[name]=(data,mode)
def checked(name,path):
    assert path.is_file() and not path.is_symlink()
    data=path.read_bytes()
    actual=sha(sha(data).encode()) if name.endswith('.setup.sha') else sha(data)
    assert checks[name]==actual,name
    return data
def git(*args):return sp.check_output(['git','-C',root,*args])
tree=git('rev-parse','HEAD:qwen3-proof').decode().strip()
layers='center interval factored final box four cached projective hidden slack price gaps'.split()
if counts:layers.append('counts')
if wide:layers.append('cover')
if arm in ('stride','packed','joined','weighted','contracted'):layers.append('wide')
if arm in ('packed','joined','weighted','contracted'):layers.append('stride')
if arm in ('joined','weighted','contracted'):layers.append('packed')
if arm in ('weighted','contracted'):layers.append('joined')
if arm=='contracted':layers.append('weighted')
if arm in ('tree','wide','stride','packed','joined','weighted','contracted'):layers.append(arm)
with tempfile.TemporaryDirectory() as tmp:
    src=Path(tmp)/'source'
    stage=Path(tmp)/'stage'
    with tarfile.open(fileobj=io.BytesIO(git('archive',tree))) as f:
        for p in f:
            if p.isdir():continue
            assert p.isfile() and '..' not in Path(p.name).parts and not p.name.startswith('/')
            file=src/p.name
            file.parent.mkdir(parents=True,exist_ok=True)
            file.write_bytes(f.extractfile(p).read())
    if arm=='joint':
        (src/'build').mkdir()
        (src/'build/akita').symlink_to(app/'build/akita')
        sp.run([sys.executable,'-B',joined/'stage.py',src,stage],check=True)
        sp.run([sys.executable,'-B',joined/'axes.py',stage],check=True)
        stage=stage/arm
    else:sp.run([sys.executable,'-B',here/'stage.py',src,stage,*layers],check=True)
    for file in sorted(src.rglob('*')):
        if not file.is_file():continue
        name=file.relative_to(src).as_posix()
        if name in ('README.md','examples/counts.rs'):continue
        path=stage/name if (stage/name).is_file() else file
        if name.startswith('device/') and (arm+'/'+path.name in checks or path.name=='stack.cuh'):
            if path.name=='advice.cuh' and not counts:assert b'Q3_FAULT' not in path.read_bytes()
            else:checked(arm+'/'+path.name if path.name!='stack.cuh' else path.name,path)
        add(name,path.read_bytes(),0o755 if name.endswith('.sh') else 0o644)
    ids=Path(tmp)/'request.ids'
    sp.run([reader,'encode',history,ids],check=True,capture_output=True)
    add('demo/request.ids',checked('vfresh.ids',ids))
for name in checks:
    if '/' not in name and name not in ('fixture.cu','stack.cuh') and (name.endswith(('.cu','.cuh')) or name=='Makefile'):
        add('build/akita-cuda/'+name,checked(name,app/'build/akita-cuda'/name))
for n in range(23,31):
    for ext in ('layout','setup'):
        f=f'{n}.{ext}'
        add('build/plan/'+f,checked(f+'.sha' if ext=='setup' else f,app/'build/plan'/f))
archive=(app/'build/akita.tar.gz').read_bytes()
assert sha(archive)=='8bd1b9fbb70dff2a50492a2f075a8e6786bc64bb3ad975bda9d21cf2c5c7a51a'
add('build/akita.tar.gz',archive)
add('demo/device.reg',checked('device.reg',reg))
add('demo/request.json',history.read_bytes())
for profile,case,label,op in [('original','basefresh','original','check'),('vectors','vfresh','vector0','check-vectors'),('pair','fresh','pair','check-pair')]:
    path=raw/f'{arm}-{label}-0.proof'
    if arm=='joint':path=raw/f'{arm}-{case}.proof'
    b=path.read_bytes()
    assert sha(b)==packets[case]
    r=json.loads(sp.check_output([reader,op,reg,pin,history,path]))
    assert r['report']['generated'] and r['report']['matches']==r['targets']==1001
    assert r['report']['predictions']==json.loads(history.read_bytes())['response']
    add('demo/'+profile+'.proof',b)
add('demo.sh',(here/'demo.sh').read_bytes(),0o755)
add('README.md',((joined if arm=='joint' else here)/(kit+'.md')).read_bytes())
add('SHA256SUMS',''.join(f'{sha(data)}  {name}\n' for name,(data,_) in sorted(files.items())).encode())
with dest.open('xb') as f,gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0,compresslevel=4) as gz:
    with tarfile.open(mode='w|',fileobj=gz) as tf:
        for name,(data,mode) in sorted(files.items()):
            info=tarfile.TarInfo('qwen3-'+kit+'/'+name)
            info.mode,info.size=mode,len(data)
            tf.addfile(info,io.BytesIO(data))
print(tree,len(files),dest.stat().st_size,sha(dest.read_bytes()))
