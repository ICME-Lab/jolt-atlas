"""Check additional signed singleton heights against the SAME policy as the deployed reader."""
import sys
import json
import subprocess as sp
from pathlib import Path
app=Path(__file__).resolve().parents[4]/'qwen3-proof'
out,cargo=map(Path,sys.argv[1:3])
out.mkdir(parents=True,exist_ok=True)
lib=(app/'native/src/lib.rs').read_text()
plan=lib[lib.index('    fn plan('):lib.index('    pub fn catalog')].replace('    fn plan(','    pub fn plan(')
layout=(app/'build/akita-cuda/stack_layout.rs').read_text().split('fn main()')[0]
src=layout+r'''
mod derive {
    use qwen3_akita::Word;
    use akita_config::{policy_of,CommitmentConfig};
    use akita_params::{ChunkedWitnessCfg,PolynomialGroupLayout,CommittedGroupBatchProfile,GroupCommitPhaseParams};
    use akita_planner::emit::GroupedGenerationRequest;
    use akita_schedules::ValidatedScheduleCatalog;
    const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
    type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
    fn check(ok:bool, msg:&'static str)->Result<()>{if !ok {return Err(msg.into())} Ok(())}
'''+plan+r'''
}
fn main() {
    let mut args = env::args_os().skip(1);
    let dir = std::path::PathBuf::from(args.next().unwrap());
    let n:usize=args.next().unwrap().to_str().unwrap().parse().unwrap();
    let a=derive::plan(n,1).unwrap().to_artifact_bytes().unwrap();
    fs::write(dir.join(format!("{n}.aks")),a).unwrap();
    write_layout::<qwen3_akita::Word>(&dir, &dir.join(format!("{n}.layout")), n, false).unwrap();
    let g=qwen3_akita::Group::new(n,1).unwrap();
    g.device_setup(BufWriter::new(File::create(dir.join(format!("{n}.setup"))).unwrap())).unwrap();
}
'''
libs={}
for row in map(json.loads, cargo.read_text().splitlines()):
    if row["reason"]=="compiler-artifact" and row["filenames"][0].endswith(".rlib"):
        libs[row["target"]["name"]]=Path(row["filenames"][0])
f=out/'layout.rs'
f.write_text(src)
cmd=['rustc','+1.99.1','--edition=2021','-O',f,'-o',out/'layout','-L',f'dependency={libs["qwen3_akita"].parent}']
for k in ['qwen3_akita','akita_params','akita_planner','akita_schedules','akita_config','akita_pcs','akita_serialization']:
    cmd.extend(['--extern',f'{k}={libs[k]}'])
sp.run(cmd,check=True)
for n in sys.argv[3:]:
    print('variables',n,flush=True)
    rc=sp.run([out/'layout',out,n]).returncode
    print('status',n,rc,flush=True)
    if (out/(n+'.layout')).exists():
        print('\n'.join((out/(n+'.layout')).read_text().splitlines()[:7]))
