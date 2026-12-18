"""Reproduce register.py on the pinned BF16 source. Run from the checkout with a private scratch path."""
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

base = Path("qwen3-4b-proof")
sys.path.insert(0, str(base.resolve()))
import register as r

root = Path(sys.argv[1])
src = root / "bf16"
dst = root / "tiles"
src.mkdir(parents=True, exist_ok=True)

def get(item):
    name, expected = item
    url = f"https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/{r.REVISION}/{name}"
    path = src / name
    if not path.is_file():
        part = path.with_suffix(".partial")
        subprocess.run(["curl","-q","--fail","--location","--silent","--show-error",
                        "--proto","=https","--retry","3","--retry-delay","3",
                        "--speed-limit","1024","--speed-time","90","--continue-at","-",
                        "--output",str(part),url],check=True)
        with part.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest() == expected
        part.rename(path)
    print(name, path.stat().st_size, flush=True)

with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(get, r.FILES.items()))
source = r.checkpoint(src)
dst.mkdir(exist_ok=True)
with (dst/"weights.bin").open("wb") as f:
    out = r.convert(source, f, dst)
pin = (base/"demo/device.reg").read_bytes()
assert out["weights"] == pin[16:48].hex()
assert (dst/"constants.bin").read_bytes() == pin[48:-256]
print(out["weights"], out["constants"])
