"""Apply the experimental paths to a clean staging tree, separately from the release."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def apply(files, delta):
    with TemporaryDirectory() as d:
        root=Path(d)
        names=[k for k in files if k.startswith('app/')]
        for k in names:
            (root/k[4:]).write_bytes(files[k])
        subprocess.run(['patch','-s','-f','-p1','-i',Path(__file__).resolve().with_name(delta)],
                       cwd=root,check=True)
        for k in names:
            files[k]=(root/k[4:]).read_bytes()
