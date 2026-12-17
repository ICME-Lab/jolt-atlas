"""Build a private research copy of the standalone CUDA author and verifier."""
from pathlib import Path
import shutil, subprocess as sp, sys
app,dst=map(lambda f:Path(f).resolve(),sys.argv[1:3])
dst.mkdir(parents=True)
for sub in ('src','device','native','cuda'):
    shutil.copytree(app/sub,dst/sub)
for name in ('Cargo.toml','Cargo.lock','build.rs','rustfmt.toml'):
    shutil.copyfile(app/name,dst/name)
(dst/'build').mkdir()
for dep in ('akita','akita-cuda'):
    (dst/'build'/dep).symlink_to(app/'build'/dep,target_is_directory=True)
for name in sys.argv[3:]:
    sp.run(['git','apply','--no-index',Path(__file__).resolve().with_name(name+'.patch')],cwd=dst,check=True)
