"""Replay a valid full-response proof with a single changed file at a time."""

import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, source = (Path(p).resolve() for p in sys.argv[1:3])
with TemporaryDirectory() as d:
    d = Path(d)
    files = {
        s: (source / s).read_bytes()
        for s in [
            "joint.akita",
            "model",
            "registered",
            "request",
            "hints",
            "bits",
            "reduction",
            "opening",
        ]
    }
    for key, b in files.items():
        (d / key).write_bytes(b)

    def run():
        return subprocess.run(
            [exe, "verify", "response", "request"], cwd=d, check=False, capture_output=True, text=True
        )

    original = run()
    if original.returncode:
        raise RuntimeError(original.stderr)
    print(original.stdout.strip())
    count = 0

    def reject(name, file, b):
        global count
        assert b != files[file]
        (d / file).write_bytes(b)
        r = run()
        if r.returncode != 1 or not r.stderr.startswith("Error: "):
            raise RuntimeError(f"unexpected outcome {name} {r.returncode} {r.stdout} {r.stderr}")
        (d / file).write_bytes(files[file])
        print("rejected", name)
        count += 1

    def flip(name, file, k):
        b = bytearray(files[file])
        b[k] ^= 1
        reject(name, file, b)

    p, r = struct.unpack("<II", files["request"][:8])
    for i in range(p + r):
        flip(f"prompt {i + 1}" if i < p else f"label {i - p + 1}", "request", 8 + i * 4)
    reject("boundary", "request", struct.pack("<II", p + 1, r - 1) + files["request"][8:])
    reject("negative ID", "request", files["request"][:-4] + b"\xff" * 4)
    for name, key, k in [
        ("schedule", "joint.akita", 0),
        ("gain", "model", 0),
        ("layer register", "registered", 0),
        ("vocabulary register", "registered", 28 * 256),
        ("embedding", "hints", 0),
        ("first Q", "hints", (p + r - 1) * 2048),
        ("middle layer", "hints", len(files["hints"]) // 2),
        ("last down", "hints", -4 * r - 2),
        ("digits", "bits", 0),
        ("sumcheck", "reduction", 0),
        ("active opening value", "reduction", -32),
        ("digit opening value", "reduction", -16),
        ("opening", "opening", 0),
    ]:
        flip(name, key, k)
    for i in range(r):
        flip(f"winner {i + 1}", "hints", -4 * (r - i))
    reject("noncanonical digit commitment", "bits", b"\xff" * 8 + files["bits"][8:])
    for key in ["request", "hints", "reduction", "opening"]:
        reject("appended " + key, key, files[key] + b"\0")
        reject("truncated " + key, key, files[key][:-1])
    print("rejected", count, "changed statements or packets")
