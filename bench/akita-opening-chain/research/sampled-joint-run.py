"""GPU part of the joined member test. The optional --public mode also receives the published coefficients."""

import os
import subprocess
import sys
import time
from pathlib import Path

planar = "--planar" in sys.argv
public = "--public" in sys.argv
for b in [1] if public else [24, 1]:
    for rep in [0, 1]:
        d = Path(f"c29b{b}/r{rep}")
        env = dict(os.environ)
        if (b == 24 or planar or public) and rep == 0:
            env["CHECK_SLOTS"] = "1"
        for command in [
            *([] if planar else [["./bridge", d, 29, b, 5]]),
            ["python3", "sampled-check.py", "attach", d, 29, "std"],
            ["./stdpcs", d, 5],
        ]:
            print("start", *command, flush=True)
            t = time.monotonic()
            subprocess.run(list(map(str, command)), env=env, check=True, timeout=50)
            print("end", command[0], "status=0", f"wall_s={time.monotonic() - t:.3f}", flush=True)
        (d / "input").unlink()
        (d / "layout-0").unlink()
