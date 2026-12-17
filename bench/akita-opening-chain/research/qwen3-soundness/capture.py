"""Read-only instrumentation of the locked reader and the public native catalog."""
from pathlib import Path
import csv, hashlib, json, os, shutil, subprocess as sp, sys, tomllib

if not __debug__:raise RuntimeError("enable assertions")
app,work,report,plan,packets,truth,history,reg=map(lambda s:Path(s).resolve(),sys.argv[1:])
work.mkdir(exist_ok=True,parents=True)
report.mkdir(exist_ok=True,parents=True)
os.environ['RAYON_NUM_THREADS']='3'
deps=app/'target/release/deps'
def program(directory,name,patch,tail):
    dest=work/name
    if dest.exists():raise FileExistsError(dest)
    shutil.copytree(directory/'src',dest)
    if name=='catalog':
        for p in directory.glob('*.pack'):shutil.copyfile(p,work/p.name)
    for file,edits in patch.items():
        p=dest/file
        content=p.read_text()
        for before,after in edits:
            assert content.count(before)==1,(file,before)
            content=content.replace(before,after)
        p.write_text(content)
    main=dest/'lib.rs'
    main.write_text(main.read_text()+'\n'+tail+'\n')
    exe=work/(name+'.exe')
    cmd=['rustc','+1.99.1','--edition=2021','--crate-name',name,'-Copt-level=1',
         '-Ccodegen-units=2','-L',f'dependency={deps}',main,'-o',exe]
    for dep in tomllib.loads((directory/'Cargo.toml').read_text())['dependencies']:
        dep=dep.replace('-','_')
        archive,=deps.glob('lib'+dep+'-*.rlib')
        cmd+=['--extern',f'{dep}={archive}']
    sp.run(cmd,check=True)
    return exe

def record(path,rows):
    with path.open('w') as f:
        out=csv.DictWriter(f,rows[0],lineterminator='\n')
        out.writeheader();out.writerows(rows)
def sha(data):return hashlib.sha256(data).hexdigest()
pin=sha(reg.read_bytes())
assert pin=='230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c'
reader=program(app,'reads',{'wire.rs':[
    *[('    pub fn '+n+'(', '    #[track_caller]\n    pub fn '+n+'(') for n in ('draw','coin','round')],
    ('            let out = crate::device::draw(', '''            let at=std::panic::Location::caller();
            eprintln!("draw {} {} {} {}:{}", self.absorbed,self.cursor,n,
                at.file().rsplit('/').next().unwrap(),at.line());
            let out = crate::device::draw(''')],
    'device.rs':[('        g.verify(root, q, &binding, &proof)?;',
        '''        eprintln!("opening {} {} {}", i, q.point.len(), proof.len());
        g.verify(root, q, &binding, &proof)?;''')]},r"""
fn main() -> Result<()> {
    let args=std::env::args().collect::<Vec<_>>();
    let reg=pcs::Registration::load(args[1].as_ref(),&args[2])?;
    for pair in args[3..].chunks_exact(2) {
        let r=policy::Request::read(pair[0].as_ref())?;
        let out=protocol::verify(&reg,&r,read_file(pair[1].as_ref(), wire::MAX_PACKET as u64)?)?;
        eprintln!("end {} {} {}",r.live(),r.response.len(),out.bytes.len());
        println!("{}",serde_json::to_string(&out.report)?);
    }
    Ok(())
}
""")
print('reader built',flush=True)
for case in json.loads(plan.read_bytes()):
    raw=packets/case['file']
    expected=next(r for r in csv.DictReader((truth/case['control']/'verified.csv').open())
                  if r['case']==case['name'])
    assert expected['pin']==pin and sha(raw.read_bytes())==expected['digest']
args=[reader,reg,pin]
for c in json.loads(plan.read_bytes()):
    args.extend((history/c['input'],packets/c['file']))
x=sp.run(args,capture_output=True,text=True)
if x.returncode:raise RuntimeError(x.stderr[-700:])
draws=[];replays=[];frames=[]
cases=json.loads(plan.read_bytes())
for line in x.stderr.splitlines():
    c=cases[len(replays)]
    info=dict(control=c['control'],case=c['name'])
    label,*values=line.split()
    if label=='draw':
        a,b,count=map(int,values[:3])
        draws.append(dict(**info,offset=b,incoming=b-a,count=count,source=values[3]))
    elif label=='opening':
        i,b,n=map(int,values)
        frames.append(dict(**info,index=i,variables=b,bytes=n))
    elif label=='end':
        live,r,n=map(int,values)
        with (packets/c['file']).open('rb') as f:
            assert f.read(8)==b'Q3cuda01'
            route=f.read(1)[0]
        actual=json.loads(x.stdout.splitlines()[len(replays)])
        expected=next(a for a in csv.DictReader((truth/c['control']/'verified.csv').open())
                      if a['case']==c['name'])
        assert sha(b''.join(i.to_bytes(4,'little') for i in actual['predictions']))==expected['predictions_sha256']
        assert actual['generated']==(expected['generated']=='True')
        replays.append(dict(**info,live=live,targets=r,bytes=n,route=route))
    else:raise RuntimeError(line[:160])
assert len(replays)==len(cases) and len(frames)==3*len(cases)
record(work/'draws.csv',draws)
record(report/'frames.csv',frames)
record(report/'replays.csv',replays)
print('packets',len(replays),'calls',len(draws),flush=True)

s='        for r in grinding.runs() {'
catalog=program(app/'native','catalog',{'stack.rs':[(s,s+'''
            println!("{}|{:?}|{:?}|{}|{}|{}|{}|{}",n,r.site(),r.kind(),r.loss_factor(),
                 r.grind_bits(),r.nonce_bits(),r.multiplicity(),r.challenge_set_bits());''')]},
    'fn main() -> Result<()> { for n in 23..=30 { Group::new(n,1)?.device_setup(std::io::sink())?; } Ok(()) }')
p=sp.run([catalog],text=True,capture_output=True,check=True)
data=[]
for line in p.stdout.splitlines():
    n,site,kind,d,g,b,m,k=line.split('|')
    data.append(dict(vars=n,site=site,kind=kind,loss=d,grind=g,nonce=b,multiplicity=m,challenge_bits=k))
assert {int(row['vars']) for row in data}==set(range(23,31))
record(report/'native.csv',data)
print('native runs',len(data))
