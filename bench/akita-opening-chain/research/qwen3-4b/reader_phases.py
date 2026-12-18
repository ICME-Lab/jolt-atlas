"""Compile an instrumented reader from the current source, using the locked Cargo artifacts."""
from pathlib import Path
import csv,json,os,shutil,statistics,subprocess as sp,sys

here=Path(__file__).resolve().parent
app=here.parents[3]/'qwen3-4b-proof'
cache,cargo,reg,raw,dest=map(Path,sys.argv[1:6])
dest.mkdir(parents=True,exist_ok=True)
cache.mkdir(parents=True,exist_ok=True)
src=cache/'timed'
shutil.copytree(Path(os.environ.get('Q4_READER',app))/'src',src,dirs_exist_ok=True)
libs={}
for row in map(json.loads,cargo.read_text().splitlines()):
    if row['reason']=='compiler-artifact' and row['filenames'][0].endswith('.rlib'):
        libs[row['target']['name']]=Path(row['filenames'][0])
p=src/'lib.rs'
code=p.read_text().splitlines()
lines=[]
labels=['wire','lead','ranges','prefix','screen','lookup','moments','matrix','rows','trace','openings']
if 'rows::read(' not in p.read_text():
    labels.remove('rows')
started=False
i=0
for line in code:
    lines.append(line)
    if line.startswith('fn lane('):
        started=True
        lines.append('    let mut clk=std::time::Instant::now();let mut at=0usize;')
    if started and line.endswith('?;') and i<len(labels):
        name=labels[i];i+=1
        lines.extend(['    let delta=clk.elapsed().as_nanos();',
                      f'    eprintln!("phase {name} {{}} {{}}",delta,io.position()-at);'])
        if i<len(labels):
            lines.append('    at=io.position();clk=std::time::Instant::now();')
assert i==len(labels)
p.write_text('\n'.join(lines)+'\n')
deps=['-L','dependency='+str(libs['qwen3_akita'].parent)]
for k in ['qwen3_akita','jolt_field','sha3','sha2','shake','serde','serde_json','libm','rayon']:
    deps.extend(['--extern',k+'='+str(libs[k])])
cmd=['rustc','+1.99.1','--edition=2021','-O',*deps]
lib=cache/'libqwen3_4b_proof.rlib'
sp.run(cmd+['--crate-name','qwen3_4b_proof','--crate-type=rlib',p,'-o',lib],check=True)
tool=cache/'timed-reader'
sp.run(cmd+['--extern','qwen3_4b_proof='+str(lib),src/'bin/reader.rs','-o',tool],check=True)
cases=[('history','packed-0'),('space','packed-1'),('sum','short-0')]
if len(sys.argv)>6:
    cases=[tuple(x.split('=')) for x in sys.argv[6:]]
args=[tool,'check',reg]
for _ in range(5):
    for name,f in cases:
        args.extend([app/'demo'/(name+'.json'),raw/(f+'.bin')])
r=sp.run(args,env={**os.environ,'RAYON_NUM_THREADS':'3'},stderr=sp.PIPE,text=True)
if r.returncode:raise RuntimeError(r.stderr)
with (dest/'reader-phases.csv').open('w') as out:
    write=csv.writer(out,lineterminator='\n').writerow
    write(['case','round','phase','milliseconds','bytes'])
    n=0
    data={}
    for line in r.stderr.splitlines():
        if line.startswith('registration_ms'):
            print(line)
            continue
        name,_=cases[n%len(cases)]
        step=n//len(cases)
        if line.startswith('phase '):
            _,part,dt,size=line.split()
            ms=int(dt)*1e-6
        else:
            assert line.startswith('verified ') and 'generated=true' in line
            _,dt,_,size,*_=line.split()
            part,ms='total',float(dt)
            n+=1
        write([name,step,part,f'{ms:.6f}',size])
        if step:
            data.setdefault((name,part),[]).append((ms,int(size)))
    assert n==5*len(cases)
for (name,part),v in data.items():
    assert len(v)==4 and len({b for t,b in v})==1
    print(name,part,round(statistics.median(t for t,b in v),3),v[0][1])
