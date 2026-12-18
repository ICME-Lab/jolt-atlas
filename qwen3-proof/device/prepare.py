"""Prepare only the signed singletons in native/stacks.pack using the pinned sibling."""
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REV = "75ff960192d10e8c86cd2250e402a1f981b55a40"
OUT = BASE / "build/akita-cuda"


def patch_source():
    sibling = Path(os.environ.get("AKITA_CUDA", BASE.parents[1] / "akita-cuda"))
    root = subprocess.check_output(["git", "-C", sibling, "rev-parse", "--show-toplevel"], text=True).strip()
    data = subprocess.check_output(["git", "-C", root, "archive", "--format=tar", REV])
    OUT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as files:
        for entry in files:
            if entry.isfile() and "/" not in entry.name:
                (OUT / entry.name).write_bytes(files.extractfile(entry).read())
    for delta in ("round-work.patch", "signed-roots.patch"):
        subprocess.run(["patch", "-s", "-f", "-p1", "-i", HERE / delta], cwd=OUT, check=True)


def layouts(cargo, dest):
    dest.mkdir(parents=True, exist_ok=True)
    raw = (BASE / "native/stacks.pack").read_bytes()
    while raw:
        n, count, length = struct.unpack_from("<III", raw)
        assert count == 1
        (dest / f"{n}.aks").write_bytes(raw[12:12+length])
        raw = raw[12+length:]
    # Keep upstream's typed witness and setup geometry. Only change its catalog
    # entry point to consume the validated signed singleton policy.
    src = (OUT / "opening-layout.rs").read_text().split("fn main()")[0]
    src = src.replace("RecursiveCommitmentConfig, ", "")
    lo, hi = src.index("    let family = Config"), src.index("    let scheme =")
    src = src[:lo] + '    let catalog = fs::read(checkout.join(format!("{variables}.aks")))?;\n' + src[hi:]
    src += '''
fn main() -> Result<()> {
    let dir = std::path::PathBuf::from(env::args_os().nth(1).unwrap());
    for n in 23..=32 {
        write_layout::<qwen3_akita::Word>(&dir, &dir.join(format!("{n}.layout")), n, false)?;
    }
    Ok(())
}
'''
    name = OUT / "stack_layout.rs"
    name.write_text(src)
    libs = {}
    for row in map(json.loads, cargo.read_text().splitlines()):
        if row["reason"] == "compiler-artifact" and row["filenames"][0].endswith(".rlib"):
            libs[row["target"]["name"]] = Path(row["filenames"][0])
    exe = OUT / "stack_layout"
    cmd = ["rustc", "+1.99.1", "--edition=2021", name, "-o", exe,
           "-L", f"dependency={libs['qwen3_akita'].parent}"]
    for key in ("qwen3_akita", "akita_config", "akita_params", "akita_pcs", "akita_serialization"):
        cmd.extend(["--extern", f"{key}={libs[key]}"])
    subprocess.run(cmd, check=True)
    subprocess.run([exe, dest], check=True)


if __name__ == "__main__":
    patch_source()
    if len(sys.argv) == 3:
        layouts(Path(sys.argv[1]), Path(sys.argv[2]))
