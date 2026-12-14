"""Extend the 24+1001 Q10 model pin with vocabulary norm buckets.

The producer first supplies the new joint.akita catalog via 'plan six'.
The input directory contains the original model, pinned registration,
and 38 original little-endian Q10 shards.
"""

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

src, dst = map(Path, sys.argv[1:])
k, v = 1024, 151936
domain = b"atlas/research/qwen3-s13/causal-28/prefix-24-plus-1001/norm-cover-128/six/v1"
base = b"atlas/research/qwen3-s13/causal-28/prefix-24-plus-1001/swiglu/six/v1"


def fingerprint(tag, path, model):
    h = hashlib.sha3_256()
    for s in [tag, b"model", (path / "joint.akita").read_bytes(), model, (path / "registered").read_bytes()]:
        h.update(len(s).to_bytes(8, "little"))
        h.update(s)
    return h.hexdigest()


model = (src / "model").read_bytes()
if fingerprint(base, src, model) != "3224195ae2397fb459a89dd317ecb9f2910ed26532b9dc0cefd06ae0f721736c":
    raise ValueError("unexpected base model or schedule")
if src.resolve() == dst.resolve():
    raise ValueError("use a separate directory")
if (src / "matrix.akita").read_bytes() != (dst / "matrix.akita").read_bytes():
    raise ValueError("weight plan changed")
# Compute squared row norms on the original integer model, no floats.
rr = np.concatenate(
    [
        np.einsum("ij,ij->i", a, a, dtype=np.int64)
        for a in (
            np.memmap(src / f"w{l:02}.i16", dtype="<i2", mode="r", shape=(16384, k)) for l in range(28, 38)
        )
    ]
)[:v]
radii = np.arange(3, 13) * 128
buckets = np.searchsorted(radii**2, rr)
if not np.all((buckets >= 0) & (buckets < len(radii))):
    raise ValueError("unsupported radius")
if not np.all(((radii[buckets] - 128) ** 2 < rr) & (rr <= radii[buckets] ** 2)):
    raise ValueError("radius mismatch")
model += buckets.astype("u1").tobytes()
(dst / "model").write_bytes(model)
for f in ["registered", "request"]:
    shutil.copyfile(src / f, dst / f)
print("norm_buckets", *np.bincount(buckets))
print("model", len(model), "sha256", hashlib.sha256(model).hexdigest())
print("registered", len((dst / "registered").read_bytes()), "pin", fingerprint(domain, dst, model))
