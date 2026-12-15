"""Retain the two-registration handoff for the causal trace."""
import subprocess,sys
from pathlib import Path
work=Path(sys.argv[1])
here=Path(__file__).resolve().parent
subprocess.run([sys.executable,'-B',str(here.parent/'norm-sums/source.py'),str(work)],check=True)
p=work/'src/bin/pool.rs'
src=p.read_text()
assert src.count('const M: usize = 342;')==1
p.write_text(src.replace('const M: usize = 342;','const M: usize = 423;'))
p=work/'sparse.py'
p.write_text(p.read_text().replace('342-polynomial','423-polynomial').replace('=342,4,4096,1024','=423,4,4096,1024').replace('I0263','I0264'))
