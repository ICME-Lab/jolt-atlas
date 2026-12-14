"""Construct fresh, inconsistent witnesses after a real 27-row panel boundary."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, original = [Path(p).resolve() for p in sys.argv[1:]]
slab = 1 << 24
plane = 1024
with TemporaryDirectory() as td:
    work = Path(td)
    for f in ["request", "model", "registered", "joint.akita", "matrix.akita"] + [
        f"w{i:02}.i16" for i in range(38)
    ]:
        (work / f).symlink_to(original / f)
    original_input = (original / "input.bin").read_bytes()
    assert len(original_input) == 12 * slab * 3 // 8 + (original / "hints").stat().st_size
    env = dict(os.environ, AKITA_PANELS="54")
    # The first sign cell of layer 0 at position 27, then a high pair.
    p2 = 9 * slab
    for name, cell in [
        ("control", None),
        ("low at position 27", 27 * 3 * plane),
        ("low at position 53", 53 * 3 * plane),
        ("second panel sign", p2),
        ("second panel top pair", p2 + 19 * 256 * plane),
        ("low padding", 6 * slab - 1),
        ("high padding", 12 * slab - 1),
    ]:
        b = bytearray(original_input)
        if cell is not None:
            i, j = divmod(3 * cell, 8)
            b[i] ^= 1 << j
        r = subprocess.run(
            [exe, "stream", "six", "request"],
            env=env,
            cwd=work,
            input=b,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if cell is None:
            r.check_returncode()
            for f in ("opening", "bits", "reduction", "hints"):
                assert (work / f).read_bytes() == (original / f).read_bytes()
            print("accepted identical control", flush=True)
        else:
            errors = [line for line in r.stderr.decode().splitlines() if line.startswith("Error: ")]
            if r.returncode != 1 or not errors:
                raise RuntimeError((name, r.returncode, r.stderr[-512:]))
            print("rejected", name, errors[-1], flush=True)
