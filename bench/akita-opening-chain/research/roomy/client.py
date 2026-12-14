"""Cold process and per-request wall clocks for the public verifier."""

import sys
import time
from pathlib import Path
from model import verify

exe, kit, keys, *cases = [Path(x) for x in sys.argv[1:]]
for folder in cases:
    start = time.monotonic_ns()
    verify(
        exe,
        kit,
        keys,
        folder,
        (folder / "request").read_bytes(),
        (folder / "answer").read_bytes(),
    )
    print("verified_ns", time.monotonic_ns() - start, flush=True)
