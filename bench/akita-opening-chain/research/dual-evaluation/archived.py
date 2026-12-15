"""I0295. Use the dual contraction in the public I0220 reader, on unmodified packets."""
from pathlib import Path
import csv,hashlib,os,re,shutil,subprocess,sys,tarfile,tempfile

src,target,work = [Path(a).resolve() for a in sys.argv[1:]]
here=Path(__file__).resolve().parent
archive=here.parents[1]/'results/direct-bins'
out=archive.parent/'dual-evaluation'
work.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(here.parent/'split-checks'))
from run import settings
assert __debug__
cpp=(here/'verify.cpp').read_text().split('int main(){')[0]+r"""
int main(){
    Grid g(256,256,0,256,256,65536);
    cutoff=4; Tree t(g);
    VE x(8),y(8),z(2);
    for(auto a:{&x,&y,&z})for(auto& b:*a)if(!(cin>>b.a.x>>b.b.x))return 2;
    auto u=weights(y),v=weights(x),f=t.numerator(x,g.b);
    try{
        for(E r:z) {
            auto q=dual(g,t,u,v,f,r);
            cout<<q.a.x<<" "<<q.b.x<<endl;
        }
    }catch(int){return 1;}
}
"""
(work/'terminal.cpp').write_text(cpp)
subprocess.run(['c++','-O3','-std=c++20','-Wall','-Wextra','-Werror','terminal.cpp','-o','terminal'],cwd=work,check=True)
shutil.copytree(src/'src',work/'src',dirs_exist_ok=True)
for name in ('Cargo.toml','Cargo.lock'):shutil.copyfile(src/name,work/name)
f=work/'src/late.inc'
s=f.read_text()
old='fn public_terminal(y: &[E], z: [E; 2]) -> Result<[E; 2]> {'
assert s.count(old)==1
s=s.replace(old,r"""
fn public_terminal(y: &[E], z: [E;2]) -> Result<[E;2]> {
    use std::process::{Command,Stdio};
    use std::io::Write;
    if y.len()!=16 { return Err("shape".into()); }
    let mut child = Command::new(std::env::var("DUAL_TERMINAL")?)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    {
        let mut pipe = child.stdin.take().ok_or("pipe")?;
        for a in y.iter().chain(z.iter()) {
            for c in a.coeffs { writeln!(pipe,"{}",c.to_canonical_u64())?; }
        }
    }
    let msg=child.wait_with_output()?;
    if !msg.status.success() {return Err("pole or terminal error".into());}
    let v=std::str::from_utf8(&msg.stdout)?.split_whitespace()
        .map(|s|s.parse::<u64>()).collect::<std::result::Result<Vec<_>,_>>()?;
    if v.len()!=4 {return Err("terminal limbs".into());}
    let mut r=[E::new(F::from_u64(v[0]),F::from_u64(v[1])),
               E::new(F::from_u64(v[2]),F::from_u64(v[3]))];
    match std::env::var("DUAL_MODE")?.as_str() {
        "compare" => if r!=reference_terminal(y,z)? {return Err("mismatch".into());},
        "only" => (),
        "0" => r[0]+=E::one(),
        "1" => r[1]+=E::one(),
        _=>return Err("mode".into())
    }
    eprintln!("dual results {} {} {} {}",v[0],v[1],v[2],v[3]);
    Ok(r)
}
fn reference_terminal(y: &[E], z: [E; 2]) -> Result<[E; 2]> {""")
f.write_text(s)
subprocess.run(['cargo','+1.99.1','build','--locked','--offline','--jobs','2','--release',
                '--features','audit','--bin','akita-fold-check'],cwd=work,check=True,
                env=dict(os.environ,CARGO_TARGET_DIR=str(target)))
shutil.copyfile(target/'release/akita-fold-check',work/'reader')
(work/'reader').chmod(0o700)
with tarfile.open(archive/'public.tar.xz') as tar:
    data={m.name:tar.extractfile(m).read() for m in tar}
assert all(hashlib.sha256(b).hexdigest()==h for h,b in data.items())
manifest=list(csv.DictReader((archive/'public.csv').open()))
with (out/'replay.csv').open('w',buffering=1) as log:
    w=csv.writer(log,lineterminator='\n')
    w.writerow('case matches only_accepted group_checks change0_rejected change1_rejected r0 i0 r1 i1'.split())
    for case in dict.fromkeys(r['case'] for r in manifest):
        v,t=case.rsplit('-',1)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for r in manifest:
                if r['case']!=case: continue
                b=data[r['sha256']]
                assert len(b)==int(r['bytes']) and Path(r['file']).name==r['file']
                (p/r['file']).write_bytes(b)
            assert len(list(p.iterdir()))==13
            vals=set()
            for mode in ('compare','only','0','1'):
                env=dict(settings(v,t),DUAL_TERMINAL=str(work/'terminal'),DUAL_MODE=mode,RAYON_NUM_THREADS='2')
                if mode=='only':env['AKITA_CHECK_ORDER']='1'
                run=subprocess.run([work/'reader','verify','six','request'],env=env,cwd=p,capture_output=True,text=True)
                msg=run.stderr+run.stdout
                if mode in ('compare','only'):
                    assert run.returncode==0 and 'accepted 1001 greedy' in msg,(case,mode,msg[-400:])
                    if mode=='only':assert 'rejected point, evaluation and order for each of 6 groups' in msg
                else:
                    assert run.returncode==1 and 'qa weighted lookup direct terminal' in msg and 'accepted ' not in msg
                v4,=re.findall(r'^dual results (\d+ \d+ \d+ \d+)$',msg,re.M)
                vals.add(v4)
            assert len(vals)==1
            w.writerow([case,2,1001,18,1,1,*vals.pop().split()])
            print('passed',case,flush=True)
assert len({r['case'] for r in manifest})==7
