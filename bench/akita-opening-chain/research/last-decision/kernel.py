"""Keep the binary trace equations and add ten final-decision planes."""
from pathlib import Path
import subprocess,sys
here=Path(__file__).resolve().parent
dest=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'binary-trace/kernel.py'),str(dest)],check=True)
code=dest.read_text()
for a,b in [('tm=200','tm=215'),('tn=133','tn=143'),('out[s*140+h]','out[s*150+h]')]:
    assert code.count(a)==1
    code=code.replace(a,b)
dest.write_text(code+'\n'+(here/'decision.cu').read_text())
