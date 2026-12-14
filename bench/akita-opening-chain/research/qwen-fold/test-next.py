"""Reject crossing next-token statements with full continuations or other jobs."""

import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, root = (Path(x).absolute() for x in sys.argv[1:])
base = root / "pnext"
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864", AKITA_BASIS="shared", AKITA_ATTN="metal")
fixed = ["registered", "model", "joint.akita"]
dynamic = ["request", "hints", "bits", "reduction", "opening"]


def verify(panel, accept, name):
    job = dict(env, AKITA_PANELS=panel)
    if accept:
        job.update(AKITA_CHECK_ORDER="1")
    status = subprocess.run(
        [exe, "verify", "six", "request"], env=job, cwd=work, text=True, capture_output=True
    )
    if accept:
        if status.returncode or "verified next token" not in status.stdout:
            raise RuntimeError((name, status.stdout, status.stderr[-600:]))
        print("accepted", name, flush=True)
        return
    if status.returncode != 1 or "accepted " in status.stdout or "Error: " not in status.stderr:
        raise RuntimeError((name, status.returncode, status.stdout, status.stderr[-600:]))
    print("rejected", name, status.stderr.strip().splitlines()[-1][:120], flush=True)


with TemporaryDirectory(dir=root) as tmp:
    work = Path(tmp)
    for f in fixed:
        shutil.copyfile(base / f, work / f)
    for label, panel in [("prefix", "prefix"), ("stop", "1024")]:
        entry = base / label
        for f in dynamic:
            shutil.copyfile(entry / f, work / f)
        assert len(list(work.iterdir())) == 8
        verify("next", True, label)
        verify(panel, False, label + " as a full continuation")
        longer = root / ("p1001" if label == "prefix" else "p1024")
        a = (entry / "request").read_bytes()
        b = (longer / "request").read_bytes()
        assert a[8:] == b[8:] and a != b
        (work / "request").write_bytes(b)
        verify("next", False, label + " boundary")
        (work / "request").write_bytes(a[:-4] + struct.pack("<I", (struct.unpack("<I", a[-4:])[0] + 1) % 151936))
        verify("next", False, label + " output")
        (work / "request").write_bytes(a)
    for f in dynamic:
        shutil.copyfile(base / "prefix" / f, work / f)
        verify("next", False, "swapped " + f)
        shutil.copyfile(base / "stop" / f, work / f)
    verify("next", True, "restored stop")
