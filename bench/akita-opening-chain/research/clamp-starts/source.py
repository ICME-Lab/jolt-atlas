"""Retain the two-registration handoff for the packed clamp trace."""
import subprocess,sys
from pathlib import Path
work=Path(sys.argv[1])
here=Path(__file__).resolve().parent
subprocess.run([sys.executable,'-B',str(here.parent/'gate-intervals/source.py'),str(work)],check=True)
p=work/'src/bin/pool.rs'
src=p.read_text()
assert src.count('const M: usize = 267;')==1
p.write_text(src.replace('const M: usize = 267;','const M: usize = 291;'))
p=work/'sparse.py'
p.write_text(p.read_text().replace('267-polynomial','291-polynomial').replace('=267,4,4096,1024','=291,4,4096,1024').replace('I0261','I0262'))
