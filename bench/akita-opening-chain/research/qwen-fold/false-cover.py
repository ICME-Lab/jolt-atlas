"""Regenerate commitments from false input. Never reuse the saved proof."""
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, source, keys = [Path(x).absolute() for x in sys.argv[1:]]
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(
    RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864", VECLIB_MAXIMUM_THREADS="4",
    AKITA_PANELS="cover", AKITA_KEYS=str(keys), AKITA_BASIS="shared",
    AKITA_RESIDENT="1", AKITA_WEIGHT_FOLD="short", AKITA_DIGIT_FOLD="packed",
    AKITA_PARTIALS="reuse", AKITA_ROW_SPLIT="7", AKITA_DIGIT_DEPTH="7",
    AKITA_LOW="metal", AKITA_GATE="metal", AKITA_ATTN="metal",
    AKITA_ALGEBRA="both", AKITA_BINS="wide", AKITA_PHASES="1",
)
p, r, *ids = struct.unpack("<II1025I", (source / "request").read_bytes())
known = set(ids[:-1])
assert p == 24 and r == 1001 and ids[-1] in known
with TemporaryDirectory() as name:
    dst = Path(name)
    for f in ["joint.akita", "matrix.akita", "model", "registered", "request", "input.bin"]:
        shutil.copyfile(source / f, dst / f)
    packed = dst / "input.bin"
    with packed.open("rb") as f:
        f.seek(-2002, 2)
        owners = struct.unpack("<1001H", f.read())
    n = sum(i == j for i, j in enumerate(owners))

    def reject(label, expected, **extra):
        action = "infer" if extra else "stream"
        with packed.open("rb") as data:
            result = subprocess.run(
                [exe, action, "six", "request"], cwd=dst, stdin=data, env=dict(env, **extra),
                text=True, capture_output=True,
            )
        end = result.stderr.strip().splitlines()[-1]
        committed = "phase,commit_digits," in result.stderr
        if (
            result.returncode != 1 or not end.startswith("Error: ") or expected not in end
            or committed != (action == "stream")
            or any((dst / f).exists() for f in ("hints", "bits", "reduction", "opening"))
        ):
            raise RuntimeError((label, result.stdout, result.stderr[-1100:]))
        print("rejected", label, "fresh commitment", int(committed), end, flush=True)

    def change(file, offset, value, label, expected):
        with file.open("r+b") as f:
            f.seek(offset, 2 if offset < 0 else 0)
            start = f.tell()
            before = f.read(len(value))
            assert len(before) == len(value) and before != value
            f.seek(start)
            f.write(value)
            f.flush()
            reject(label, expected)
            f.seek(start)
            f.write(before)

    # The final prediction does not affect any input row. Choose a distinct existing
    # token, leaving the same exception set and the entire causal trace untouched.
    false = min(i for i in known if i != ids[-1] and i != 151645)
    change(dst / "request", -4, struct.pack("<I", false), "wrong last label", "known vocabulary candidate wins")
    change(packed, -2002, struct.pack("<HH", 1, 0), "unrooted assignment", "point to a root")

    for word, j, label in [
        (max(i for i in range(151936) if i not in known), n - 1, "last unknown gap"),
        (ids[-1], 0, "exception gap"),
    ]:
        plane = 28 * 42 * 1024 + (word // 1024 * n + j) * 9
        index = 3 * (plane * 1024 + word % 1024)
        with packed.open("rb") as f:
            f.seek(index // 8)
            value = f.read(1)[0] ^ (1 << (index % 8))
        change(packed, index // 8, bytes([value]), label, "terminal identity")

    # A dishonestly low maximum may make the geometric search succeed.
    # The producer must still enforce the recomputed bound before packing.
    fake = dst / "underestimate"
    fake.write_bytes(struct.pack("<i", -(1 << 31)) * (10 * r))
    reject("untrusted decode underestimates", "head cover bound or gap width", AKITA_HEAD_MAXIMA=str(fake))
    fake.write_bytes(struct.pack("<i", (1 << 31) - 1) * (10 * r))
    reject("no feasible cover", "no strict cover", AKITA_HEAD_MAXIMA=str(fake))
