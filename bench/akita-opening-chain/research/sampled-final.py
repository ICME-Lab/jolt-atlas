"""Join the published g test to two standard plane-major Akita openings.
From a clean scratch directory, after sampled-actual.sh FLASH EXAMPLE
python3 .../sampled-final.py stage EXAMPLE
Recompute the public anchor with sampled-root.sh, using SAMPLED_SINGLE=1 SAMPLED_N=29.
For a fresh GPU run: sampled-joint-run.py --public, then
python3 .../sampled-final.py issue EXAMPLE OUTPUT
python3 .../sampled-final.py verify EXAMPLE OUTPUT FIXTURE CATALOG
"""

import runpy
import shutil
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

assert __debug__ and sys.byteorder == "little"
example = Path(sys.argv[2]).resolve()
if sys.argv[1] == "stage":
    for name in ("model-id", "cycles"):
        shutil.copyfile(example / name, name)
api = runpy.run_path(str(Path(__file__).with_name("sampled-single.py")))
a = api["a"]
sha, pair = a["sha"], a["pair"]
case = Path("c29b1")
reps = [case / f"r{i}" for i in range(2)]
weights = (example / "weights").read_bytes()
raw = weights[18 * 24 + 50 * 32 :]
assert len(raw) == 1532920 * 24
assert a["model"] == (example / "model-id").read_bytes()
if sys.argv[1] == "stage":
    assert a["model"] == sha((example / "cycles").read_bytes())
assert (example / "input-id").read_bytes() == sha(weights + a["model"])


def inputs(digest):
    assert len(digest) == 32
    tag = a["header"](1)
    req = pair(0, 13) + digest
    seal = sha(tag + a["api"]["inclusion"](0, req, b""))
    cols, idx = a["selected"](seal)
    return tag, req, seal, cols, idx


if sys.argv[1] == "stage":
    tag, req, seal, cols, idx = inputs((example / "digest").read_bytes())
    assert cols == (example / "columns").read_bytes()
    Path("public-g").write_bytes(raw)
    case.mkdir(exist_ok=True)
    (case / "planar").touch()
    (case / "columns").write_bytes(cols)
    (case / "indices").write_bytes(idx)
    for i, d in enumerate(reps):
        d.mkdir(exist_ok=True)
        (d / "seal").write_bytes(sha(seal + pair(i, 2)))
        (d / "indices").write_bytes(idx)
    print("selected public g", sha(raw).hex(), "columns", sha(cols).hex())
elif sys.argv[1] == "issue":
    items = [(example / k).read_bytes() for k in ("first", "digest", "second")]
    views = [(d / "rounds").read_bytes() for d in reps]
    for d, v in zip(reps, views):
        assert v[:36864] == (example / "reference").read_bytes()
        assert (case / "trusted").read_bytes() == (d / "payload").read_bytes()
    items.extend((views[0], views[1][36864:]))
    items.extend((d / "proof").read_bytes() for d in reps)
    Path(sys.argv[3]).write_bytes(api["framed"](items))
    print("all 4608 partial sums matched the untimed integer oracle in both repetitions")
else:
    assert sys.argv[1] == "verify"
    packet = Path(sys.argv[3]).read_bytes()
    fixture, catalog = (Path(x).resolve() for x in sys.argv[4:6])
    first, digest, second, v0, v1, p0, p1 = api["decode"](packet)
    tag, req, seal, cols, idx = inputs(digest)
    assert idx == (case / "indices").read_bytes() and cols == (case / "columns").read_bytes()
    nums = array("Q", raw)
    sums = [sum(nums[h::3]) % a["G"] for h in range(3)]
    y = a["target"](v0[:36864], sums)
    left = b""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("parameters", "input-id", "weights"):
            shutil.copyfile(example / name, root / name)
        for i, (view, proof) in enumerate(((v0, p0), (v0[:36864] + v1, p1))):
            alpha, pt, end, st = a["verify"](0, 29, 1, 11, tag, req, None, view, None, (seal, i, "planar"))
            left += alpha + pt + end[:16]
            d = root / f"r{i}"
            d.mkdir()
            for name, x in (
                ("proof", proof),
                ("statement", st),
                ("indices", idx),
                ("payload", (case / "trusted").read_bytes()),
            ):
                (d / name).write_bytes(x)
            args = []
            if (reps[i] / "parts").exists():
                shutil.copyfile(reps[i] / "parts", d / "parts")
                args = ["require-parts"]
            if (reps[i] / "statement").exists():
                assert st == (reps[i] / "statement").read_bytes()
            subprocess.run([fixture, catalog, d, "29", "verify", case, *args], check=True)
        for name, x in (
            ("first", first),
            ("digest", digest),
            ("second", second),
            ("columns", cols),
            ("targets", y),
            ("left", left),
        ):
            (root / name).write_bytes(x)
        subprocess.run([example / "actual", "packet"], check=True, cwd=root)
    print(
        f"public g joined packet bytes={len(packet)} first={len(first)} second={len(second)} "
        f"view={len(v0) + len(v1)} openings={len(p0) + len(p1)} digest+lengths=60 sha256={sha(packet).hex()}"
    )
