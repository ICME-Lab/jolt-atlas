"""Apply the experimental paths to a clean staging tree, separately from the release."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def apply(files, delta, native=False):
    with TemporaryDirectory() as d:
        root=Path(d)
        names=[k for k in files if (k.endswith('.cu') and '/' not in k if native else k.startswith('app/'))]
        for k in names:
            (root/Path(k).name).write_bytes(files[k])
        subprocess.run(['patch','-s','-f','-p1','-i',Path(__file__).resolve().with_name(delta)],
                       cwd=root,check=True)
        for k in names:
            files[k]=(root/Path(k).name).read_bytes()

def signed_trial(files):
    apply(files,"signed-root.patch",native=True)
    files['q4_marks.cuh']=Path(__file__).with_name("q4_marks.cuh").read_bytes()
    files['app/main.cu']=(b'#include "q4_marks.cuh"\n'+files['app/main.cu']
        .replace(b'int failed=0;',b'int failed=0; GPU(q4_report(true));')
        .replace(b'if(status[1]||',b'GPU(q4_report(false)); if(status[1]||'))
    files["h100.py"]=files["h100.py"].replace(b"'global'",b"'global','native','npack','nfold','nsplit','ntile'")
