"""Construct an isolated writer and reader. Keep the original final level."""
from pathlib import Path
import shutil, subprocess, sys

here=Path(__file__).resolve().parent
base,work=map(Path,sys.argv[1:])
subprocess.run([sys.executable,here.parent/'cuda-leaves/attach.py',base,work],check=True)
src=work/'src'
s=(src/'residual.rs').read_text()
a=s.index('fn descend(')
b=s.index('\nfn product(',a)
code=s[a:b].replace('fn descend(','fn upper(')
assert code.count('for depth in x.len()..n {')==1
code=code.replace('for depth in x.len()..n {','for depth in x.len()..n-1 {')
(src/'device_probe.rs').write_text((here/'host.rs').read_text()+'\n'+code)
