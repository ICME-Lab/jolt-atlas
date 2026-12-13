"""Transpose two neighboring limbs before Akita, leaving the INT8 layout unchanged.
Run in a second temporary directory with the linked data as the argument.
"""

import hashlib
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1])
for b in (1, 24):
    case = Path(f"c29b{b}")
    case.mkdir(exist_ok=True)
    (case / "planar").write_text("one contiguous 2^21-word plane per address\n")
    for name in ("columns", "indices"):
        shutil.copyfile(src / case / name, case / name)
    for c in range(b):
        m = case / f"m{c}"
        m.mkdir(exist_ok=True)
        for name in ("indices", "targets", "first", "second", "digest"):
            shutil.copyfile(src / m / name, m / name)
    for rep in (0, 1):
        d = case / f"r{rep}"
        d.mkdir(exist_ok=True)
        for name in ("indices", "seal", "rounds", "check"):
            shutil.copyfile(src / d / name, d / name)
        s = (src / d / "statement").read_bytes()
        assert len(s) == 512
        tag = hashlib.sha256(b"public-planes/v1" + s[:32]).digest()
        (d / "statement").write_bytes(tag + s[48:384] + s[32:48] + s[384:])
