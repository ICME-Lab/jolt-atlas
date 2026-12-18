"""Assemble a reproducible offline verification and H100 source bundle."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

app = Path(__file__).resolve().parent
base = app.parent / "qwen3-proof"
out = app / "build/qwen3-4b.tar.gz"
prefix = "qwen3-4b"
files = {}


def place(name, data, executable=False):
    assert name not in files
    files[name] = (data, 0o755 if executable else 0o644)


def add(path):
    place(str(path.relative_to(app.parent)), path.read_bytes(), path.name.endswith(".sh"))


def tree(path):
    for p in path.rglob("*"):
        if p.is_file():
            add(p)


for name in ["Cargo.toml", "Cargo.lock", "README.md", "demo.sh", "register.py"]:
    add(app / name)
for name in ["src", "device"]:
    tree(app / name)
for stem in ["history", "space", "sum", "sample"]:
    for ext in ["json", "proof"]:
        add(app / "demo" / f"{stem}.{ext}")
for name in ["device.reg", "history-pair.proof"]:
    add(app / "demo" / name)
for stem in ["26", "30", "32", "joint"]:
    for ext in ["layout", "header" if stem == "joint" else "setup"]:
        add(app / "build/plan" / f"{stem}.{ext}")
cuda = app / "build/cuda"
add(cuda / "Makefile")
for p in cuda.glob("*.cu*"):
    if p.suffix in (".cu", ".cuh") and "-check" not in p.name:
        add(p)
add(base / "build/akita.tar.gz")
add(base / "build.sh")
tree(base / "native")
add(app.parent / "LICENSE")
place("demo.sh", b'#!/usr/bin/env bash\nexec "$(dirname "$0")/qwen3-4b-proof/demo.sh" "$@"\n', True)
place("README.md", b"Run `./demo.sh check` for offline verification. See [the manual](qwen3-4b-proof/README.md) for the GPU path, assumptions and model inputs.\n")

def cargo(*args):
    return subprocess.check_output(["cargo", "+1.99.1", *args, "--locked", "--offline"], cwd=app, text=True)


meta = json.loads(cargo("metadata", "--format-version=1"))
jolt = next(x for x in meta["packages"] if x["name"] == "jolt-field")
root = next(p for p in Path(jolt["manifest_path"]).parents if (p / "LICENSE-MIT").is_file())
for name in ["LICENSE-APACHE", "LICENSE-MIT"]:
    place("vendor/" + name + "-jolt", (root / name).read_bytes())
with TemporaryDirectory() as d:
    vendor = Path(d) / "vendor"
    config = cargo("vendor", "--versioned-dirs", str(vendor))
    place(".cargo/config.toml", (config.replace(str(vendor), "vendor") + "\n[net]\noffline = true\n").encode())
    for p in vendor.rglob("*"):
        if p.is_file():
            place(str(p.relative_to(d)), p.read_bytes(), bool(p.stat().st_mode & 0o111))
place("SHA256SUMS", "".join(f"{hashlib.sha256(files[key][0]).hexdigest()}  {key}\n"
                            for key in sorted(files)).encode())
tmp = out.with_suffix(".part")
with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=5) as gz:
    with tarfile.open(fileobj=gz, mode="w") as tar:
        for name in sorted(files):
            data, mode = files[name]
            info = tarfile.TarInfo(prefix + "/" + name)
            info.mode, info.size = mode, len(data)
            tar.addfile(info, io.BytesIO(data))
tmp.replace(out)
print(hashlib.sha256(out.read_bytes()).hexdigest(), out.name, sep="  ")
