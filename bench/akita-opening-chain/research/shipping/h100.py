"""Connected Qwen3 trials on one H100. The supervisor owns the time and cost caps."""
import csv, glob, hashlib, json, os, shutil, subprocess as sp, sys, time, tempfile
from pathlib import Path

if not __debug__ or os.geteuid()==0:
    raise RuntimeError("Use assertions and a non-root process")
root=Path.cwd()
out=root/'results'
out.mkdir()
reader=root/'reader'
reader.mkdir()
t0=time.monotonic()
def log(*s): print(round(time.monotonic()-t0,2),*s,flush=True)
def save(name,data): (out/name).write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while data:=f.read(8<<20): h.update(data)
    return h.hexdigest()
def get(*cmd): return sp.check_output(cmd,text=True).strip()
sp.run(['sha256sum','--check','--quiet','inputs.sha256'],check=True)
paths=[]
for prefix in sys.path+['/usr/local/cuda','/usr/local/cuda/targets/x86_64-linux']:
    for pattern in ['nvidia/*/lib','nvidia/cu*/lib','lib64','lib','torch/lib']:
        paths+=glob.glob(str(Path(prefix)/pattern))
os.environ['LD_LIBRARY_PATH']=':'.join([p for p in paths if Path(p).is_absolute() and Path(p).is_dir()]+[os.getenv('LD_LIBRARY_PATH','')])
os.environ.update(RUST_MIN_STACK='67108864',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',CUDA_MODULE_LOADING='EAGER',CUDA_CACHE_PATH=str(root/'cache'),
                  Q3_PROGRESS='1',MALLOC_ARENA_MAX='4')
import numpy as np
import prepare
smi=get('nvidia-smi','--query-gpu=name,memory.total,driver_version,compute_cap','--format=csv,noheader')
assert 'H100' in smi and '9.0' in smi and '\n' not in smi
config=json.loads(Path('job.json').read_bytes())
quota=Path('/sys/fs/cgroup/cpu.max')
cpus=quota.read_text().strip() if quota.exists() else 'max'
available=min(len(os.sched_getaffinity(0)),int(cpus.split()[0])//int(cpus.split()[1]) if not cpus.startswith('max') else 128)
threads=max(1,min(config['threads'],available))
os.environ['RAYON_NUM_THREADS']=str(threads)
exe=root/'qwen3-proof'
info=dict(device=smi,numpy=np.__version__,python=sys.version.split()[0],threads=threads,
 cpu=next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
 quota=cpus,affinity=len(os.sched_getaffinity(0)),executable=digest(exe),
 bundle_manifest=digest(Path('inputs.sha256')))
save('machine.json',info)
log('machine',info)
folder=Path('/workspace/akita-qwen3-v1')
assert folder.is_dir() and not folder.is_symlink()
source=folder/('once24-'+config['weights'])
assert not source.is_symlink()
fill=not source.exists()
download=conversion=0.
if fill:
    rev='c1899de289a04d12100db370d81485cdf75e47ca'
    url=f'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{rev}/model.safetensors'
    raw=folder/('bf16-'+prepare.CHECKPOINT+'.safetensors')
    assert not raw.is_symlink()
    start=time.monotonic()
    if not raw.exists():
        log('initialize pinned BF16 cache')
        tmp=root/'source'
        with tmp.open('xb') as f:
            sp.run(['curl','-fsSL','--proto','=https','--retry','2','--max-time','100',url],stdout=f,timeout=175,check=True)
        assert digest(tmp)==prepare.CHECKPOINT
        stage=folder/('new-'+str(time.time_ns()))
        shutil.copyfile(tmp,stage)
        assert digest(stage)==prepare.CHECKPOINT
        stage.rename(raw)
    download=time.monotonic()-start
    log('converting')
    start=time.monotonic()
    temp=Path(tempfile.mkdtemp(dir=folder))
    prepare.convert(raw,temp)
    assert digest(temp/'tiles.bin')==config['weights']
    assert digest(temp/'constants.bin')==config['constants']
    temp.rename(source)
    conversion=time.monotonic()-start
staged=root/'model'
staged.mkdir()
measure=[]
for i in range(2):
    p=source/'tiles.bin'
    assert p.is_file() and not p.is_symlink() and p.stat().st_size==1545601024
    start=time.monotonic()
    data=p.read_bytes()
    elapsed=time.monotonic()-start
    assert hashlib.sha256(data).hexdigest()==config['weights']
    hashed=time.monotonic()-start
    if i==0:
        (staged/'tiles.bin').write_bytes(data)
        shutil.copyfile(source/'constants.bin',staged/'constants.bin')
    measure.append(dict(pass_index=i,bytes=len(data),read_s=elapsed,checked_s=hashed,
                        staged_s=time.monotonic()-start,MB_s=len(data)/elapsed/1e6))
    del data
log('reusable model',fill,measure)
save('volume.json',dict(filled=fill,download_s=download,conversion_s=conversion,reads=measure))
reg=root/'public.reg'
assert digest(reg)==config['pin']
def run(label,cmd,route=None):
    env=os.environ.copy()
    if route=='implicit': env['Q3_IMPLICIT']='1'
    else: env.pop('Q3_IMPLICIT',None)
    if label.removesuffix('-prove') in config.get('audit',[]): env['Q3_AUDIT']='1'
    if label.removesuffix('-prove') in config.get('stock',[]): env['Q3_STOCK']='1'
    path=root/(label+'.raw')
    errors=root/(label+'.log')
    op=cmd[0]
    log(label,op)
    start=time.monotonic()
    with path.open('xb') as f,errors.open('xb') as e:
        p=sp.Popen([exe,*cmd],cwd=reader if op in ['verify','check'] else root,stdout=f,stderr=e,env=env)
        _,status,usage=os.wait4(p.pid,0)
        p.returncode=os.waitstatus_to_exitcode(status)
    seconds=time.monotonic()-start
    if p.returncode!=0:
        log('failed',label,p.returncode)
        print(errors.read_text()[-1900:],flush=True)
        raise RuntimeError('worker command failed')
    rows=[json.loads(x)for x in path.read_text().splitlines()]
    if op!='infer':
        setup=[json.loads(line)for line in errors.read_text().splitlines()if line.startswith('{')]
        calls=[x.split()[1:] for x in errors.read_text().splitlines() if x.startswith('root ')]
        if op=='prove' and 'Q3_STOCK' not in env:
            assert len(calls)==6*len(rows)
            assert all((x[-1]=='true')==('Q3_AUDIT' in env) for x in calls)
        save(label+'.json',dict(kernels=calls,wall_s=seconds,maxrss_B=usage.ru_maxrss*1024,user_s=usage.ru_utime,
                                system_s=usage.ru_stime,setup=setup,rows=rows))
    log('ok',label,round(seconds,4),[(round(r.get('seconds',0),4),r.get('packet_bytes',0),r['report']['matches'])for r in rows])
    return rows
def sha(x): return hashlib.sha256(np.array(x,dtype='<i4').tobytes()).hexdigest()
if config.get('reference',True):
    check=[]
    for name,v in zip(config['panel'],run('device',['infer',staged,*config['panel']]),strict=True):
        check.append(dict(case=name,h=sha(v['final_h']),leaders=sha(v['leaders']),predictions=sha(v['report']['predictions'])))
    save('integer.json',check)
    assert check==config['expected']
    log('integer equality',len(check))
seen={}
for job in config['jobs']:
    label,route,names=job
    pairs=[]
    for i,name in enumerate(names):
        pairs.extend((root/name,root/f'{label}-{i}.packet'))
    author=run(label+'-prove',['prove',staged,reg,config['pin'],*pairs],route)
    verifier=run(label+'-verify',['verify',reg,config['pin'],*pairs])
    receipts=[]
    for i,(name,u,v) in enumerate(zip(names,author,verifier,strict=True)):
        packet=pairs[2*i+1]
        assert u['report']==v['report']==seen.setdefault(name,u['report'])
        assert u['packet_bytes']==v['packet_bytes']==packet.stat().st_size
        assert u['pin']==v['pin']==config['pin']
        assert u['sources']==v['sources'] and u['targets']==v['targets']
        assert [u['report'][x] for x in ('matches','first_difference','generated')]==config['reports'][name]
        h=digest(packet)
        if config.get('same'):
            assert h==config['same'][route+'-'+name]
        receipts.append(dict(name=name,route=route,hash=h))
        if name in config['return'] and not (out/(route+'-'+name+'.proof')).exists():
            shutil.copyfile(packet,out/(route+'-'+name+'.proof'))
    save(label+'-hashes.json',receipts)
    log('verified',label)
log('complete')
