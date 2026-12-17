"""Single-threaded controller. Each timed pair has two new native processes."""
import os, json, csv, subprocess as sp, sys, time, struct, hashlib, glob
from pathlib import Path
if not __debug__:raise RuntimeError("assertions required")
assert os.geteuid()!=0
root=Path.cwd()
out=Path('results')
out.mkdir()
os.environ.update(RAYON_NUM_THREADS='4',RUST_MIN_STACK='67108864',OPENBLAS_NUM_THREADS='1',
    OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_MODULE_LOADING='EAGER',CUDA_CACHE_PATH=str(root/'cache'))
sp.run(['sha256sum','--check','--quiet','inputs.sha256'],check=True)
import numpy as np
from policy import evaluate
def sha(b):return hashlib.sha256(b).hexdigest()
def get(cmd):
    return sp.run(cmd,capture_output=True,text=True,check=True).stdout.strip()
def note(name,row):
    p=out/(name+'.csv')
    with p.open('a') as f:
        w=csv.DictWriter(f,row,lineterminator='\n')
        if not f.tell():w.writeheader()
        w.writerow(row)
def read(path):return Path(path).read_text().strip()
def save(name,data):
    (out/name).write_text(json.dumps(data,indent=2)+'\n')
paths=[]
for prefix in sys.path+['/usr/local/cuda','/usr/local/cuda/targets/x86_64-linux']:
    for pattern in ['nvidia/*/lib','nvidia/cu*/lib','lib64','lib','torch/lib']:
        paths.extend(glob.glob(str(Path(prefix)/pattern)))
paths=[p for p in paths if Path(p).is_absolute() and Path(p).is_dir()]
os.environ['LD_LIBRARY_PATH']=':'.join(paths+[os.getenv('LD_LIBRARY_PATH','')])
smi=get(['nvidia-smi','--query-gpu=name,memory.total,driver_version,compute_cap','--format=csv,noheader'])
assert 'H100' in smi and '9.0' in smi and '\n' not in smi
info=dict(device=smi,numpy=np.__version__,python=sys.version.split()[0],threads=4,
  cpu=next(x.split(':')[1].strip() for x in read('/proc/cpuinfo').splitlines() if x.startswith('model name')),
  quota=read('/sys/fs/cgroup/cpu.max') if Path('/sys/fs/cgroup/cpu.max').exists() else 'unknown',
  affinity=len(os.sched_getaffinity(0)),executable=sha(Path('readout').read_bytes()),ptx=sha(Path('grid.ptx').read_bytes()),
  bundle_manifest=sha(Path('inputs.sha256').read_bytes()))
save('machine.json',info);print(info,flush=True)
data=json.loads(read('cases.json'))
folder=Path('/workspace/akita-qwen3-v1')
assert folder.is_dir() and not folder.is_symlink()
target=folder/('q10-embedding-'+data['sha']+'.i16')
assert not target.is_symlink()
fill=not target.exists()
if fill:
    v=np.fromfile('plane',dtype='i1').astype('<i2')
    v[np.fromfile('pos',dtype='<u4')]=np.fromfile('rescue',dtype='<i2')
    assert sha(v)==data['sha']
    temp=target.with_suffix('.'+str(time.time_ns()))
    with temp.open('xb') as f:
        v.tofile(f);f.flush();os.fsync(f.fileno())
    temp.rename(target);del v
t=time.perf_counter()
a=target.read_bytes()
elapsed=time.perf_counter()-t
assert len(a)==data['size'] and sha(a)==data['sha']
checked=time.perf_counter()-t
Path('private/W').write_bytes(a)
note('volume',dict(first_fill=int(fill),bytes=len(a),read_s=elapsed,checked_s=checked,
  staged_s=time.perf_counter()-t,MB_s=len(a)/elapsed/1e6,sha256=sha(a)))
del a
reader=Path('reader');reader.mkdir()
for name in ['public','catalog']:(reader/name).symlink_to(root/name)
assert not (reader/'private').exists()
catalog=read('catpin')
pin=read('registered').split(',')[0]
cols='action setup model io query project layout product edges coefficients sumcheck rows opening warm live padded groups changes negative original'.split()
def command(op,i,j,profile):
    args=[str(root/'readout'),op,catalog,pin,str(j),i]
    env=os.environ.copy()
    if profile and op=='prove':env['CUDA_PROFILE']='1'
    start=time.perf_counter()
    p=sp.Popen(args,cwd=root if op=='prove' else reader,stdout=sp.PIPE,stderr=sp.PIPE,env=env)
    _,status,usage=os.wait4(p.pid,0);p.returncode=os.waitstatus_to_exitcode(status)
    elapsed=time.perf_counter()-start
    stdout=p.stdout.read().decode();stderr=p.stderr.read().decode()
    assert not p.returncode,(op,i,j,p.returncode,stdout[:256],stderr[-1200:])
    d=dict(zip(cols,stdout.strip().splitlines()[-1].split(','),strict=True))
    assert d.pop('action')==op
    d.update(wall=elapsed,rss=usage.ru_maxrss*1024)
    if op=='prove':
        for line in stderr.splitlines():
            tag,*values=line.split(',')
            if tag=='kernel':
                note('kernels',dict(item=i,mode=data['modes'][j],name=values[0],calls=values[1],milliseconds=values[2]))
            elif tag=='setup':d.update(zip(['device_setup','static_h2d','resident'],values,strict=True))
            elif tag=='cuda':d.update(zip(['launches','h2d','d2h','peak_alloc'],values,strict=True))
            else:print('diagnostic',line[:256],flush=True)
        assert int(d['launches'])>0
    return d
def pair(i,j,r,pos):
    key=i+'-'+str(j);ref=data['cases'][key]
    profile=r<0
    print('start',i,j,r,flush=True)
    a=command('prove',i,j,profile)
    path=reader/'packet'
    Path('packet').replace(path)
    packet=path.read_bytes()
    native=command('verify',i,j,False)
    wire=len(packet)
    k=4+struct.unpack_from('<I',packet)[0]
    f=packet[k+4:k+4+struct.unpack_from('<I',packet,k)[0]]
    inp=Path('public',i).read_bytes()
    start=time.perf_counter()
    policy=evaluate(inp,f)
    duration=time.perf_counter()-start
    for t in ['decisions_sha256','proposal_sha256']:assert policy[t]==data['samples'][i][t]
    for t in ['mismatch','first_or_end']:assert str(policy[t])==ref[t]
    for t in cols[14:]:assert native[t]==a[t]==ref[t]
    digest=sha(packet)
    if (i=='996' and j==1 and r==0) or digest!=ref['packet_sha256']:(out/'packet').write_bytes(packet)
    assert digest==ref['packet_sha256'] and wire==int(ref['wire']),(i,j,wire,digest)
    row=dict(item=i,targets=ref['targets'],mode=data['modes'][j],trial=r,position=pos,
        **{k:a[k] for k in cols[14:]},**{f'{s}_{k}':v for s,d in [('author',a),('reader',native)] for k,v in d.items() if k not in cols[14:]},
        policy_s=duration,mismatch=policy['mismatch'],first_or_end=policy['first_or_end'],wire=wire,packet_sha256=digest)
    note('profiles' if profile else 'trials',row)
    print('pass',i,j,r,a['warm'],native['warm'],wire,flush=True)
for r in range(3):
    for a,i in enumerate(data['items']):
        v=list(range(len(data['modes'])));k=(a+2*r)%len(v);v=v[k:]+v[:k]
        if (a+r)%2:v.reverse()
        for pos,j in enumerate(v):pair(i,j,r,pos)
for pos,j in enumerate(range(6)):pair('1245',j,-1,pos)
print('complete',flush=True)
