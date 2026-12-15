"""Retain the two-registration handoff for the wider gate trace."""
import subprocess,sys
from pathlib import Path
work=Path(sys.argv[1])
here=Path(__file__).resolve().parent
subprocess.run([sys.executable,'-B',str(here.parent/'state-link/source.py'),str(work)],check=True)
p=work/'src/bin/pool.rs'
src=p.read_text()
assert src.count('const M: usize = 237;')==1
p.write_text(src.replace('const M: usize = 237;','const M: usize = 267;'))
p=work/'sparse.py'
p.write_text(p.read_text().replace('237-polynomial','267-polynomial').replace('=237,4,4096,1024','=267,4,4096,1024').replace('I0259','I0261'))
