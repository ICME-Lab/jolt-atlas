"""Move the sole weight input out of reach before the warm request."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

exe, keys, jp, en = (Path(s).resolve() for s in sys.argv[1:5])
kind = sys.argv[5] if len(sys.argv) > 5 else "aligned"
assert kind in ("columns", "aligned")
with tempfile.TemporaryDirectory(dir=keys.parent) as d:
    root = Path(d)
    path = root / "weights"
    path.mkdir()
    for i in range(38):
        os.link(keys / f"w{i:02}.mask", path / f"w{i:02}.mask")
    dirs = [root / "jp", root / "en"]
    for dest, ref in zip(dirs, [jp, en]):
        dest.mkdir()
        for f in (
            "request",
            "model",
            "matrix.akita",
            "joint.akita",
            "digit.akita",
            "registered",
            "hints",
        ):
            if kind != "columns" or f != "digit.akita":
                shutil.copyfile(ref / f, dest / f)
        os.link(ref / "digits.i8", dest / "digits.i8")
    args = [exe, "prove", kind, "request", dirs[1]]
    env = dict(
        os.environ,
        AKITA_RESIDENT="1",
        AKITA_KEYS=str(path),
        AKITA_DIGIT_DEPTH="4",
        AKITA_PARTIALS="reuse",
        AKITA_ROW_SPLIT="7",
    )
    with subprocess.Popen(
        args, cwd=dirs[0], env=env, text=True, stderr=subprocess.STDOUT, stdout=subprocess.PIPE
    ) as p:
        warm = 0
        for line in p.stdout:
            print(line.strip(), flush=True)
            if line.startswith("resident load bytes 598329536 "):
                path.rename(root / "detached")
                print("detached all 38 mask files before the first projection", flush=True)
            warm += line.startswith("resident load bytes 0 new weight commitments 0")
        if p.wait() or warm != (2 if kind == "columns" else 1) or path.exists():
            raise RuntimeError("warm proof did not complete without weight files")
    for dest, ref in zip(dirs, [jp, en]):
        for f in ("hints", "bits", "reduction", "opening"):
            if (ref / f).read_bytes() != (dest / f).read_bytes():
                raise RuntimeError((ref, f))
        print("identical", dest.name, "packet without weight files")
    # A private copy of only the first shard. Keep every coefficient
    # in range, while violating the signed i32 accumulation certificate.
    shutil.copyfile(jp / "w00.i16", dirs[0] / "w00.i16")
    with (dirs[0] / "w00.i16").open("r+b") as w:
        for i in range(512):
            w.seek(2 * i * 1024)
            w.write((2047).to_bytes(2, "little"))
    if kind == "columns":
        os.link(jp / "w01.i16", dirs[0] / "w01.i16")
    del env["AKITA_KEYS"]
    res = subprocess.run(args[:4], cwd=dirs[0], env=env, capture_output=True, text=True, check=False)
    if res.returncode != 1 or "unsafe projected weight half" not in res.stderr:
        raise RuntimeError(res.stderr)
    print("rejected unsafe signed accumulator before GPU dispatch")
