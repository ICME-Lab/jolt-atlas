"""Prepare matched CPU and CUDA meters in two private source directories."""
from pathlib import Path
import shutil,sys
h=Path(sys.argv[1])
b=h.parent/'opening-transcript'
deep=h/'compare'
def edit(p,a,c):
    s=p.read_text()
    assert s.count(a)==1,a
    p.write_text(s.replace(a,c))
for sub in ['akita','spongefish']:
    shutil.copytree(b/sub,deep/sub,dirs_exist_ok=True)
p=deep/'spongefish/src/lib.rs'
edit(p,'if !m.work && (n==32','if m.clock && !m.work && (n==32')
proto=deep/'akita/crates/akita-prover/src/protocol'
p=proto/'prove/fold/mod.rs'
for marker,label,stop in [
    ('let opening = &OperationCtx::new','prepare_fold',None),
    ('let ring_switch = ring_switch_finalize','ring_finalize','let Stage1ProveOutput {'),
    ('let physical_l2 = prepare_physical_l2_batch','stage2_prepare','let Stage2ProveOutput {')]:
    edit(p,marker,f'let _{label}=akita_transcript::measure::span("{label}");\n    '+marker)
    if stop:edit(p,stop,f'drop(_{label});\n    '+stop)
p=proto/'ring_relation.rs'
for k in ['opening_rows','_grind']:
    marker='let '+k+'_span ='
    label=k.lstrip('_')
    edit(p,marker,f'let _{label}_timer=akita_transcript::measure::span("{label}");\n        '+marker)
    t='drop('+k+'_span);'
    edit(p,t,t+f' drop(_{label}_timer);')
for folder,src in [('cpu',b/'build/src'),('meter',h/'build/src')]:
    root=deep/folder
    shutil.copytree(src,root/'src',dirs_exist_ok=True)
    shutil.copyfile(b/'build/Cargo.lock',root/'Cargo.lock')
    toml=(b/'build/Cargo.toml').read_text().replace(str(b/'akita'),str(deep/'akita'))
    (root/'Cargo.toml').write_text(toml)
    if folder=='cpu':
        edit(root/'src/data.rs','#[link(name = "Accelerate", kind = "framework")]','')
        edit(root/'src/main.rs','fn main() -> Result<()> {','fn main() -> Result<()> { assert_eq!(root::method(),0);')
    # Exclude diagnostic output from opening and warm timers.
    p=root/'src/main.rs'
    edit(p,'    spongefish::measure::finish("app");','''    let log_start=Instant::now();
    spongefish::measure::finish("app");
    let mut logging=elapsed(log_start);''')
    edit(p,'        spongefish::measure::finish("opening");','''        let log_start=Instant::now();
        spongefish::measure::finish("opening");
        logging+=elapsed(log_start);''')
    edit(p,'let open_s = elapsed(timer);','let open_s = elapsed(timer)-logging;')
    edit(p,'let warm = elapsed(start);','let warm = elapsed(start)-logging;')
