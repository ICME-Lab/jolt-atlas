"""Stage the pinned CUDA sources in a private build directory."""
from pathlib import Path
import shutil
import subprocess

app = Path(__file__).resolve().parent
base = app.parent/'qwen3-proof'
src = base/'build/akita-cuda'
dst = app/'build/cuda'
dst.mkdir(parents=True, exist_ok=True)
for p in sorted(src.glob("*.cu*")):
    if p.suffix in ('.cu', '.cuh') and '-check' not in p.name:
        shutil.copyfile(p, dst/p.name)
shutil.copyfile(src/'Makefile', dst/'Makefile')
shutil.copyfile(base/'device/stack.cuh', dst/'stack.cuh')
for change in ['joined.patch', 'signed.patch', 'carry.patch']:
    subprocess.run(['patch', '-s', '-f', '-p1', '-i', app/change], cwd=dst, check=True)
