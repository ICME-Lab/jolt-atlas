"""Run only on the GPU host with prebuilt binaries. Inputs and outputs are synthetic."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(*cmd, slots=False, limit=90):
    t = time.monotonic()
    env = dict(os.environ)
    if slots:
        env["CHECK_SLOTS"] = "1"
    print("start", *cmd, "isolated" if slots else "", flush=True)
    try:
        code = subprocess.run(list(map(str, cmd)), env=env, timeout=limit).returncode
    except subprocess.TimeoutExpired:
        code = 124
    print("end", cmd[0], f"status={code} wall_s={time.monotonic() - t:.3f}", flush=True)
    return code == 0


def proof(n, B, width, standard, slots):
    case = Path(f"c{n}b{B}")
    d = case / f"d{width}"
    d.mkdir(exist_ok=True)
    for name in ["seal", "indices"]:
        shutil.copyfile(case / name, d / name)
    if not (d / "statement").is_file():
        if not run(f"./bridge{width}", d, n, B, 5):
            return
    dest = d if standard else d / "reduced"
    dest.mkdir(exist_ok=True)
    if not standard:
        for name in ["statement", "indices"]:
            shutil.copyfile(d / name, dest / name)
    if not run("python3", "sampled-check.py", "attach", dest, n, "std" if standard else "."):
        return
    try:
        run("./stdpcs" if standard else "./pcs", dest, 5, slots=slots)
    finally:
        (dest / "input").unlink(missing_ok=True)
        (dest / "layout-0").unlink(missing_ok=True)


action = sys.argv[1]
if action == "prepare":
    run(
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit",
        "--format=csv,noheader",
    )
    run("python3", "sampled-check.py", "materialize")
elif action == "control":
    run("./walk", 3, limit=165)
    run("./activation", limit=40)
elif action == "initial":
    proof(29, 24, 11, True, True)
    proof(29, 24, 11, False, False)
elif action == "remaining":
    for n in (29, 28, 30):
        for b in (1, 24):
            for width in (11, 13):
                if (n, b, width) != (29, 24, 11):
                    proof(n, b, width, True, b == 24 and width == 11)
            if n != 29 and b == 24:
                proof(n, b, 11, False, False)
elif action == "fallback":
    for n in (29, 28, 30):
        for b in (1, 24):
            for width in (11, 13):
                if not Path(f"c{n}b{b}/d{width}/reduced/proof").exists():
                    proof(n, b, width, False, b == 24 and width == 11)
else:
    raise ValueError(action)
