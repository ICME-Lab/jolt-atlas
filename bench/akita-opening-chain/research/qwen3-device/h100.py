"""GPU-only Akita control. The separate trusted reader runs after retrieval."""
from pathlib import Path
import glob, hashlib, json, os, shutil, subprocess as sp, sys, time
if not __debug__ or os.geteuid()==0:
    raise RuntimeError("use unprivileged worker")
root=Path.cwd()
out=root/'results'
out.mkdir()
clock=time.monotonic()
def log(*a):print(round(time.monotonic()-clock,3),*a,flush=True)
def get(*cmd):return sp.check_output(cmd,text=True).strip()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):(out/name).write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
def run(label,cmd):
    log('start',label)
    start=time.monotonic()
    with (out/(label+'.log')).open('w') as f:
        a=sp.run(cmd,stdout=f,stderr=sp.STDOUT)
    log('exit',label,a.returncode,round(time.monotonic()-start,3))
    data=(out/(label+'.log')).read_text(errors='replace')
    if a.returncode:log(data[-3000:])
    return a.returncode==0
sp.run(['sha256sum','--check','--quiet','inputs.sha256'],check=True)
os.environ.update(HOME=str(root),CUDA_MODULE_LOADING='EAGER',CUDA_CACHE_PATH=str(root/'cache'))
mount=Path('/workspace/akita-qwen3-v1')
assert mount.is_dir()
setup_cache=mount/'stack-word-v1'
setup_cache.mkdir(exist_ok=True)
for p in root.glob('*.setup.sha'):
    key=p.read_text()
    assert len(key)==64 and key.isalnum()
    start=time.monotonic()
    dest=p.with_suffix('')
    shutil.copyfile(setup_cache/key,dest)
    t=time.monotonic()-start
    assert digest(dest)==key
    log('setup cached',dest.name,dest.stat().st_size,round(t,6))
for p in root.glob('*.setup'):
    key=digest(p)
    if not (setup_cache/key).is_file():
        shutil.copyfile(p,setup_cache/key)
        assert digest(setup_cache/key)==key
smi=get('nvidia-smi','--query-gpu=name,memory.total,driver_version,compute_cap','--format=csv,noheader')
assert 'H100' in smi and '9.0' in smi and '\n' not in smi
log('device',smi)
quota=Path('/sys/fs/cgroup/cpu.max')
cpus=quota.read_text().strip() if quota.exists() else 'max'
threads=min(16,len(os.sched_getaffinity(0)),max(1,int(cpus.split()[0])//int(cpus.split()[1])) if not cpus.startswith('max') else 128)
nvcc=shutil.which('nvcc') or next(iter(sorted(glob.glob('/usr/local/cuda*/bin/nvcc'))),None)
info=dict(device=smi,threads=threads,quota=cpus,manifest=digest(root/'inputs.sha256'),
          python=sys.version.split()[0],compiler=nvcc,make=shutil.which('make'),cxx=shutil.which('g++'))
save('machine.json',info)
log('environment',nvcc,threads,info['make'],info['cxx'])
if not nvcc:
    assert run('toolkit',[sys.executable,'-m','pip','install','--no-cache-dir','--target','cuda',
        'nvidia-cuda-nvcc>=13.2,<13.3','nvidia-cuda-runtime>=13.2,<13.3','nvidia-cuda-cccl>=13.2,<13.3'])
    nvcc=str(next((root/'cuda').glob('**/bin/nvcc')))
info['nvcc']=get(nvcc,'--version').splitlines()[-1]
os.environ['PATH']=str(Path(nvcc).parent)+':'+os.environ['PATH']
log('toolkit',info['nvcc'])
save('machine.json',info)
# Separate immutable object cache by exact source and compiler identity.
def build():
    lib=Path('build/sm_90/libakita_cuda.a')
    keys=sorted([q for q in root.glob('*.cu*') if q.name not in ('fixture.cu','stack.cuh')]+[Path('Makefile')])
    ident=hashlib.sha256((info['nvcc']+'sm90'+''.join(digest(p) for p in keys)).encode()).hexdigest()
    cache=mount/('signed-lib-'+ident)
    lib.parent.mkdir(parents=True,exist_ok=True)
    if (cache/'ready').is_file():
        shutil.copyfile(cache/lib.name,lib)
        assert digest(lib)==(cache/'ready').read_text()
        log('cache hit',lib.stat().st_size)
    else:
        assert run('build',['make','-j'+str(threads),'CUDA_ARCH=sm_90','NVCC='+nvcc,str(lib)])
        cache.mkdir(exist_ok=True)
        shutil.copyfile(lib,cache/lib.name)
        (cache/'ready').write_text(digest(lib))
    info['library']=digest(lib)
    save('machine.json',info)
    return str(lib)
release=(root/'app/build.sh').is_file()
if not release:lib=build()
if (root/'bench.json').is_file():
    cases=json.loads((root/'bench.json').read_bytes())
    reg=(root/'device.reg').read_bytes()
    pin=(root/'pin').read_text().strip()
    assert hashlib.sha256(reg).hexdigest()==pin
    folder=mount/('once24-'+reg[15:79].decode())
    assert folder.is_dir() and not folder.is_symlink()
    if release:
        # Invoke the actual documented build with no cached native object.
        folder_gpu=root/'build/akita-cuda'
        folder_gpu.mkdir(parents=True)
        plan=root/'build/plan'
        plan.mkdir()
        for p in [*root.glob('*.cu*'),root/'Makefile']:
            if p.name not in ('fixture.cu','stack.cuh'):shutil.copyfile(p,folder_gpu/p.name)
        (root/'app').rename(root/'device')
        script=root/'device/build.sh'
        script.chmod(0o700)
        os.environ['JOBS']=str(threads)
        assert run('compile',['./device/build.sh','cuda'])
        info.update(build_script=digest(script),binary=digest(plan/'author'),
                    library=digest(folder_gpu/'build/sm_90/libakita_cuda.a'))
        save('machine.json',info)
        for p in [*root.glob('*.layout'),*root.glob('*.setup')]:
            (plan/p.name).symlink_to(p)
        if (root/'run-author.sh').is_file():
            assert run('kit',['bash','./run-author.sh',str(folder)])
            (root/'work/new.proof').replace(out/'kit.proof')
        os.chdir(plan)
    else:
        def author(name,archive):
            assert run('compile-'+name,[nvcc,'-arch=sm_90','-std=c++17','-O3','--expt-relaxed-constexpr',
                          '-I.','app/main.cu',archive,'-lcublas','-l:libcrypto.so.3','-o',name])
            info[name]=digest(Path(name))
        if Path('app/check-counts.cu').is_file():
            assert run('compile-counts',[nvcc,'-arch=sm_90','-std=c++17','-O3','--expt-relaxed-constexpr',
                '-I.','app/check-counts.cu',lib,'-lcublas','-l:libcrypto.so.3','-o','counts'])
            assert run('counts',['./counts'])
        author('author',lib)
        if Path('grouped.txt').is_file():
            Path('build').rename('cyclic')
            Path('grouped.txt').replace('duplex.cuh')
            primary=info['library']
            author('grouped',build())
            info['grouped_library']=info['library']
            info['library']=primary
        save('machine.json',info)
    passed=True
    fingerprints={}
    for case in cases:
        label=case['label']
        exe='./grouped' if case.get('grouped') else './author'
        args=[exe,str(folder),str(root/'device.reg'),pin]+[str(x) for x in case['shape']]+[case['method']]
        for i,req in enumerate(case['requests']):
            args.extend([str(root/(req+'.ids')),str(out/f'{label}-{i}.proof')])
        os.environ.pop('Q3_DIRECT_FORMS',None)
        if case.get('direct_forms'):os.environ['Q3_DIRECT_FORMS']='1'
        os.environ.pop('Q3_GLOBAL_HIST',None)
        os.environ.pop('Q3_HALF_HIST',None)
        if case.get('global_hist'):os.environ['Q3_GLOBAL_HIST']='1'
        if case.get('half_hist'):os.environ['Q3_HALF_HIST']='1'
        os.environ.pop('Q3_DETAIL',None)
        if case.get('detail'):os.environ['Q3_DETAIL']='1'
        os.environ.pop('Q3_CANONICAL',None)
        if case.get('canonical'):os.environ['Q3_CANONICAL']='1'
        os.environ.pop('Q3_MOMENT_PAIRS',None)
        if case.get('dense'):os.environ['Q3_MOMENT_PAIRS']='1'
        os.environ.pop('Q3_DUPLICATE',None)
        if case.get('duplicate'):os.environ['Q3_DUPLICATE']='1'
        os.environ.pop('Q3_SEPARATE',None)
        if case.get('separate'):os.environ['Q3_SEPARATE']='1'
        os.environ.pop('Q3_KEEP_PAIRS',None)
        if case.get('retain'):os.environ['Q3_KEEP_PAIRS']='1'
        os.environ.pop('Q3_SERIAL',None)
        if not case.get('overlap',True):os.environ['Q3_SERIAL']='1'
        ok=run(label,args)
        for s in (out/f'{label}.log').read_text().splitlines():
            if not s.startswith('phase '):log(label,s[:220])
        expected={i for i,req in enumerate(case['requests']) if req.startswith('bad')}
        rows=[s.split() for s in (out/f'{label}.log').read_text().splitlines() if s.startswith('replay ')]
        assert [int(r[1]) for r in rows]==list(range(len(case['requests'])))
        failed={int(r[1]) for r in rows if int(r[4])}
        assert expected<=failed
        if failed!=expected:
            passed=False
            log(label,'unexpected rejection',sorted(failed-expected))
        assert all(int(rows[i][3])==0 and int(rows[i][4])==1 for i in expected)
        passed &= ok==(not expected)
        for i,req in enumerate(case['requests']):
            f=out/f'{label}-{i}.proof'
            if i in failed:
                assert int(rows[i][3])==0 and not f.exists()
                continue
            assert f.is_file()
            sha=digest(f)
            if req in fingerprints:
                log(label,i,'same packet',sha==fingerprints[req])
                if sha==fingerprints[req]:f.unlink()
                else:passed=False
            else:fingerprints[req]=sha
        if not ok and not fingerprints:break
    save('digests.json',fingerprints)
    assert passed
    log('complete')
    sys.exit(0)
assert run('fixture',[nvcc,'-arch=sm_90','-std=c++17','-O3','fixture.cu',lib,'-o','fixture'])
passed=True
for path in sorted(root.glob('*.layout')):
    n=path.stem
    ok=run('test-'+n,['./fixture',n])
    passed &= ok
    if ok:log((out/f'test-{n}.log').read_text().strip())
assert passed
log('complete')
