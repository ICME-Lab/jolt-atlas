"""macOS physical memory high water marks of cold starts serving two requests."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

gpu, keys, *dirs = (Path(s).resolve() for s in sys.argv[1:])
assert len(dirs) == 4
with tempfile.TemporaryDirectory(dir=keys.parent) as tmp:
    root = Path(tmp)
    for mode, refs in [("aligned", dirs[:2]), ("columns", dirs[2:])]:
        for slot, ref in enumerate(refs):
            d = root / (mode + str(slot))
            d.mkdir()
            for f in ["request", "model", "registered", "matrix.akita", "joint.akita", "hints"]:
                shutil.copyfile(ref / f, d / f)
            if mode == "aligned":
                shutil.copyfile(ref / "digit.akita", d / "digit.akita")
            os.link(ref / "digits.i8", d / "digits.i8")

    print("device,mode,trial,order,rss_bytes,peak_footprint_bytes,jp_projection_gpu_ms,en_projection_gpu_ms")
    for trial in range(3):
        for j, mode in enumerate(["aligned", "columns"][:: (-1) ** trial]):
            refs = dirs[:2] if mode == "aligned" else dirs[2:]
            first, second = [root / (mode + str(k)) for k in range(2)]
            env = dict(
                os.environ,
                AKITA_KEYS=str(keys),
                AKITA_RESIDENT="1",
                AKITA_PARTIALS="reuse",
                AKITA_WEIGHT_FOLD="stock",
                AKITA_ROW_SPLIT="7",
                AKITA_DIGIT_DEPTH="7",
                RAYON_NUM_THREADS="4",
                RUST_MIN_STACK="67108864",
            )
            p = subprocess.run(
                ["/usr/bin/time", "-l", gpu, "prove", mode, "request", second],
                env=env,
                cwd=first,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if p.returncode:
                raise RuntimeError(p.stdout)
            for dest, ref in zip([first, second], refs):
                for f in ["bits", "opening", "reduction", "hints"]:
                    if (ref / f).read_bytes() != (dest / f).read_bytes():
                        raise RuntimeError((mode, dest, f))
            rss, foot = [
                re.search(r"(\d+)\s+" + tag, p.stdout)[1]
                for tag in ["maximum resident set size", "peak memory footprint"]
            ]
            ms = re.findall(r"shared Metal row projection (.+?) active .+? GPU ms ([\d.]+)", p.stdout)
            assert len(ms) == 2 and ms[0][0] == ms[1][0], p.stdout
            print(ms[0][0], mode, trial, j, rss, foot, ms[0][1], ms[1][1], sep=",", flush=True)
