"""Apply I0573 to the scratch I0570 executable, leaving its original reader available."""
import os, shutil, subprocess, sys
from pathlib import Path
old,new=map(Path,sys.argv[1:])
shutil.copytree(old/'src',new/'src',dirs_exist_ok=True)
for f in ['Cargo.toml','Cargo.lock']:shutil.copyfile(old/f,new/f)
with (new/'Cargo.toml').open('a') as f:f.write('\n[[bin]]\nname="slabs"\npath="src/main.rs"\n')
def edit(file,old,newtext):
    path=new/'src'/(file+'.rs')
    s=path.read_text()
    assert s.count(old)==1,old
    path.write_text(s.replace(old,newtext))
edit('main','args.len() == 7','args.len() == 8')
edit('main','"edges"|"stars"','"local"|"stars"')
edit('main','let tag = digest(&[b"tied-terminal-v1",','''let cap = args[7].parse::<usize>()?;
    ensure(matches!(cap,21|22|23|24|25|26), "cap")?;
    CAP.set(cap).unwrap();
    let tag = digest(&[b"tied-slabs-v1", &[cap as u8],''')
edit('main','terminal(&input,args[6]=="stars")','terminal(&input,true)')
edit('main','    let pack_s = elapsed(timer);','''    let pack_s = elapsed(timer);
    let original=edges.len();
    let start_known=Instant::now();
    if args[6]=="local" {
        let mut first=vec![None;V];
        for (t,&id) in term.ids.iter().enumerate(){first[id].get_or_insert(t);}
        let mut keep=vec![];
        for (pos,value) in edges {
            if let Some(t)=first[pos%V] {
                let y=&p.y[pos/V*K..][..K];
                ensure(score(&term.initial[t*K..][..K],y,0)==value,"local score")?;
            } else {keep.push((pos,value))}
        }
        edges=keep;
    }
    eprintln!("local,{},{},{}",original-edges.len(),edges.len(),elapsed(start_known));''')
edit('main','m.neg.len(), edges.len()','m.neg.len(), original')
edit('sum','fn layout(n: usize)', '''static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
fn layout(n: usize)''')
edit('sum','        a.push(s.next_power_of_two().max(16384));','''        let mut z=s.next_power_of_two().max(16384);
        while z < (1 << *CAP.get().unwrap_or(&21)) && a.last()==Some(&z) {
            a.pop();
            z*=2;
        }
        a.push(z);''')
edit('terms','        for &(pos, k) in &m.disp {','''        let mut offsets=vec![0usize];
        for a in &high {offsets.push(offsets.last().unwrap()+a.len()*K*16);}
        for &(pos, k) in &m.disp {''')
edit('terms','let i = idx >> 21;', 'let i = offsets.partition_point(|&v|v<=idx)-1;')
edit('terms','idx % (1 << 21)','idx-offsets[i]')
edit('terms','for (k, piece) in chunks.iter().enumerate() {','for piece in chunks {')
edit('terms','m.nodes[k << 21..]','m.nodes[full.len()..]')
env=dict(os.environ,CARGO_TARGET_DIR=str(old/'target'))
for args in [['test'],['rustc','--release']]:
    subprocess.run(['cargo','+1.99.1',*args,'--bin','slabs','--offline','--locked','-j2']+
        (['--','-C','opt-level=1'] if args[0]=='rustc' else []),cwd=new,env=env,check=True)
shutil.copy2(old/'target/release/slabs',new/'slabs')
