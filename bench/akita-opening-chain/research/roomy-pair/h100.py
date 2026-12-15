"""Run the pinned native pair, I0142, and I0223 on the same ephemeral H100."""
from pathlib import Path
import csv,os,re,shutil,subprocess as sp,sys,traceback
import gpu
from gpu import run,root,job,env,sha,record,kit,keys,manifest,sources,releases,init_nvml,gpu_bytes
n=gpu.N
expected={}
def filehash(d,name):
    return sha(d/name)

def startup():
    assert os.geteuid() and __debug__
    for f in [job,root/'home',root/'tmp']:
        f.mkdir()
    sp.run(['sha256sum','-c','inputs.sha256'],check=True,stdout=sp.DEVNULL)
    init_nvml()
    d=sp.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    assert 'H100 80GB HBM3' in d and '\n' not in d
    version='import torch,numpy,sys;print(sys.version.split()[0],torch.__version__,numpy.__version__,torch.cuda.is_available())'
    host=Path('/proc/cpuinfo').read_text()
    record('machine',dict(device=d,versions=sp.check_output([sys.executable,'-c',version],env=env,text=True).strip(),
        cpu_model=re.search(r'^model name\s+: (.*)',host,re.M)[1],cores=os.cpu_count(),
        cpu=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),memory=Path('/sys/fs/cgroup/memory.max').read_text().strip(),
        glibc=os.confstr('CS_GNU_LIBC_VERSION'),gpu_idle_B=gpu_bytes(),pairs=n))
    shutil.copyfile('inputs.sha256',job/'inputs.sha256')
    run('weights',[sys.executable,'layout.py',kit,keys])
    assert sha(keys/'matrix.i16')=='789c15a046847a06deb909192d0e3f2ec063e644aa44a3423efd60c6226a28cd'
    reg,_=run('registration',[root/'pair-gnu','register'],keys)
    assert reg.splitlines()[-1].strip()==(root/'pin').read_text().strip(),reg[-300:]
    assert sha(keys/'registered')==sha(root/'public/registered')
    (root/'old/keys/matrix.i16').symlink_to(keys/'matrix.i16')

def independent():
    name='separate'
    paths=[]
    for i,case in enumerate(sources*n):
        paths.append(shutil.copytree(root/'inputs'/case,root/name/f'{i}-{case}'))
    logs,w=run(name,[sys.executable,'model.py','prove',root/'roomy',kit,root/'old/keys',*paths,'--device','cuda'])
    releases(name,[[d/'core' for d in paths[j:j+2]] for j in range(0,2*n,2)],w)
    traces=[row.split() for row in logs.splitlines() if row.startswith('proof ')]
    for item,case,d in zip(traces,sources*n,paths,strict=True):
        for k in ('core','bridges','answer','request'):assert filehash(d,k)==manifest[case][k+'_sha256']
        assert item[-3]==manifest[case]['logits']
    checked,_=run(name+'-verify',[sys.executable,'client.py',root/'roomy',kit,root/'old/public',*paths])
    assert checked.count('accepted ')==2*n

def timed(abi,workers,threads):
    exe=root/('pair-'+abi)
    name=f'{abi}-{workers}x{threads}'
    folder=root/name
    env['RAYON_NUM_THREADS']=str(threads)
    logs,w=run(name,[sys.executable,'dispatch.py',exe,root,folder,'cuda',str(workers),str(n)])
    groups=[[folder/f'{i}-{s}-{case}' for s,case in enumerate(sources)] for i in range(n)]
    releases(name,[[d/'core' for d in g] for g in groups],w)
    times=[l.split() for l in logs.splitlines() if l.startswith('pair ')]
    assert len(times)==n and [int(t[1]) for t in times]==list(range(n))
    for i,(t,group) in enumerate(zip(times,groups)):
        for s,(case,d) in enumerate(zip(sources,group)):
            assert manifest[case]['logits']==t[14+s]
            for key in ['bridges','request','answer']:
                assert filehash(d,key)==manifest[case][key+'_sha256']
            assert filehash(d,'core')==expected[s]['core_sha256']
            assert int(t[4+s])==int(expected[s]['delivered_B'])
            assert int(t[6])==int(expected[s]['shared_B'])
    # Each complete view is byte-identical to the locally verified copy.
    # Check distinct views again on this ABI, in a process without the model file as input.
    checked,_=run(name+'-verify',[sys.executable,'h100.py','check',exe,*groups[0]])
    assert checked.count('accepted ')==2
    records=[]
    for j in range(workers):
        f=folder/f'worker-{j}.log'
        lines=[l.split() for l in f.read_text().splitlines() if l.startswith('ns ')]
        for i,(_,c,r,o) in zip(range(j,n,workers),lines,strict=True):
            records.append(dict(pair=i,worker=j,commit_ns=int(c),reduction_ns=int(r),opening_ns=int(o),
                pair_ns=int(times[i][13]),order_wait_ns=int(times[i][16])))
    record(name+'-parts',sorted(records,key=lambda r:r['pair']))
    record(name+'-checks',dict(identical_views=2*n,standalone_replays=2,workers=workers,rayon=threads,
        delivered_B=[int(e['delivered_B']) for e in expected],shared_B=int(expected[0]['shared_B'])))
    print('matched',name,2*n,flush=True)

def profile():
    env.update(RAYON_NUM_THREADS='4',AKITA_OPEN_PHASES='1')
    try:
        logs,_=run('stages',[sys.executable,'pair.py','timed',root/'pair-gnu',root,root/'stages','cuda','2'])
        for s,case in enumerate(sources):
            assert all(sha(root/f'stages/{i}-{s}-{case}/core')==expected[s]['core_sha256'] for i in range(2))
    finally:env.pop('AKITA_OPEN_PHASES',None)

def main():
    global expected
    expected=[r for r in csv.DictReader((root/'reference.csv').open()) if r['pair']=='0']
    assert len(expected)==2
    startup()
    bad=[]
    for action in [gpu.native,independent,('musl',1,4),('gnu',1,4),('gnu',1,12),('gnu',2,6),('gnu',4,4),profile]:
        try:
            if isinstance(action,tuple):timed(*action)
            else:action()
        except Exception:
            bad.append(str(action))
            traceback.print_exc()
    if bad:raise RuntimeError(bad)
    print('all checked',flush=True)

if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:
        import torch
        from pair import verify
        torch.set_num_threads(4)
        assert sys.argv[1]=='check'
        for side,d in enumerate(sys.argv[3:]):
            verify(Path(sys.argv[2]),kit,root/'public',Path(d),side)
