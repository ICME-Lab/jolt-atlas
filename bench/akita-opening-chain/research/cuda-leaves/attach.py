"""Attach a small test entry in a disposable prepared project directory."""
from pathlib import Path
import shutil
import sys

old,target=map(lambda p:Path(p).resolve(),sys.argv[1:3])
target.mkdir(parents=True,exist_ok=True)
for name in ("Cargo.toml","Cargo.lock"):
    shutil.copyfile(old/name,target/name)
src=target/"src"
shutil.copytree(old/"src",src,dirs_exist_ok=True)
shutil.copyfile(Path(__file__).with_name("host.rs"),src/"device_probe.rs")
p=src/"main.rs"
key="fn main() -> Result<()> {"
s=p.read_text()
assert s.count(key)==1
p.write_text("#![allow(dead_code)]\n"+s.replace(key,key+'''
    response::residual::device_probe::probe(&std::env::args().skip(2).collect::<Vec<_>>())
}
fn model_main() -> Result<()> {'''))
p=src/"response.rs"
s=p.read_text()
assert s.count("mod residual;")==1
p.write_text(s.replace("mod residual;","pub(crate) mod residual;"))
p=src/"residual.rs"
p.write_text(p.read_text()+'\n#[path = "device_probe.rs"]\npub(crate) mod device_probe;\n')
