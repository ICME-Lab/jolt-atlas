"""Export one public request and its two proofs, with no prover state or programs."""

import argparse
import json
import re
import tarfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path, help="model/service or small/smoke")
parser.add_argument("request", type=int, help="zero-based index in the first batch")
parser.add_argument("out", type=Path)
a = parser.parse_args()
root = a.run.parent
files = {}
for name in ("ivk/key.bin", "ivk/leaf/0.bin", "config/policy.txt", "config/layout.txt", "config/KL.bin"):
    files[name] = root / name
files["example.req"] = a.run / "verify" / f"req-{a.request}.req"
for side in ("native", "akita"):
    rows = json.loads((a.run / f"{side}.index").read_text())
    (stem,) = (s for s, batch, i in rows if batch == 0 and i == a.request)
    if not re.fullmatch("[0-9a-f]{64}", stem):
        raise ValueError("invalid spool entry")
    for ext in ("y", "proof"):
        files[f"{side}/output.{ext}"] = a.run / side / "out" / f"{stem}.{ext}"
if files["native/output.y"].read_bytes() != files["akita/output.y"].read_bytes():
    raise ValueError("different responses")
with tarfile.open(a.out, "x:gz", compresslevel=1) as archive:
    for name, path in files.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(name)
        archive.add(path, arcname=name, recursive=False)
