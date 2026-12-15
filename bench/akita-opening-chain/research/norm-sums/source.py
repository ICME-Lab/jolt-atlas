"""Retain the two-registration handoff for the normalized state trace."""
import subprocess,sys
from pathlib import Path
work=Path(sys.argv[1])
here=Path(__file__).resolve().parent
subprocess.run([sys.executable,'-B',str(here.parent/'clamp-starts/source.py'),str(work)],check=True)
p=work/'src/bin/pool.rs'
src=p.read_text()
assert src.count('const M: usize = 291;')==1
p.write_text(src.replace('const M: usize = 291;','const M: usize = 342;'))
p=work/'sparse.py'
p.write_text(p.read_text().replace('291-polynomial','342-polynomial').replace('=291,4,4096,1024','=342,4,4096,1024').replace('I0262','I0263'))
