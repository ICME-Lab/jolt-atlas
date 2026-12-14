"""Replay a valid full-response proof with a single changed file at a time."""

import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, source = (Path(p).resolve() for p in sys.argv[1:3])
paired = sys.argv[3:4] in (["six"], ["duo"])
bundle = sys.argv[3:4] in (["bundle"], ["duo"])
bound = int(os.environ.get("AKITA_PANELS", 0))
if bound:
    assert paired and not bundle
panels = (bound + 26) // 27 if bound else 1
low = {54: 6, 216: 24, 1024: 84}[bound] if bound else 3 if paired else 4
nd = low + 3 * panels
pair = bundle or sys.argv[3:4] == ["pair"]
slot = int(sys.argv[4]) if pair else None
if pair:
    assert slot in (0, 1)
schedule = "bundle.akita" if bundle else "pair.akita" if pair else "joint.akita"

with TemporaryDirectory() as d:
    d = Path(d)
    files = {
        s: (source / s).read_bytes()
        for s in [
            schedule,
            "model",
            "registered",
            "request",
            "hints",
            "bits",
            "reduction",
            "opening",
        ]
    }
    if pair:
        files["branch"] = (source / "branch").read_bytes()
        assert len(files["branch"]) == 800 + (10 + nd) * 16
    for key, b in files.items():
        (d / key).write_bytes(b)

    kind = {256: "response", 1024: "chat", 1792: "mlp", 3584: "pair", 512: "bundle"}[len(files["bits"])]

    if len(sys.argv) == 4:
        assert (sys.argv[3] in ("rows", "aligned") and kind == "mlp") or (
            sys.argv[3] in ("six", "columns") and kind == "response"
        )
        kind = sys.argv[3]

    if paired and bundle:
        assert kind == "bundle"
        kind = "duo"
    assert (kind in ("pair", "bundle", "duo")) == pair and (kind in ("bundle", "duo")) == bundle
    compact = kind in ("columns", "bundle", "six", "duo")

    def run(at=slot):
        return subprocess.run(
            [exe, "verify", kind, "request"] + ([str(at)] if pair else []),
            cwd=d,
            check=False,
            capture_output=True,
            text=True,
        )

    original = run()
    if original.returncode:
        raise RuntimeError(original.stderr)
    print(original.stdout.strip())
    count = 0

    def reject(name, file, b, reason=None):
        global count
        assert b != files[file]
        (d / file).write_bytes(b)
        r = run()
        if r.returncode != 1 or not r.stderr.startswith("Error: "):
            raise RuntimeError(f"unexpected outcome {name} {r.returncode} {r.stdout} {r.stderr}")
        if reason and reason not in r.stderr:
            raise RuntimeError((name, r.stderr))
        (d / file).write_bytes(files[file])
        print("rejected", name)
        count += 1

    def flip(name, file, k):
        b = bytearray(files[file])
        b[k] ^= 1
        reject(name, file, b)

    base = 0
    if pair:
        wrong = run(1 - slot)
        if wrong.returncode != 1 or not wrong.stderr.startswith("Error: "):
            raise RuntimeError("wrong slot")
        print("rejected wrong slot")
        count += 1
        width = 256 if bundle else 1792
        base = slot * width
        for j in range(25):
            flip(f"sibling hash {j}", "branch", 32 * j)
        for j in range(10):
            flip(f"peer suffix {j}", "branch", 800 + 16 * j)
        for j in range(nd):
            flip(f"peer evaluation {j}", "branch", 960 + 16 * j)
        for j in range(width // 256):
            flip(f"peer commitment {j}", "bits", (1 - slot) * width + 256 * j)
        path = files["branch"]
        reject("reordered siblings", "branch", path[32:64] + path[:32] + path[64:])
        reject(
            "noncanonical coordinate",
            "branch",
            path[:800] + b"\xff" * 8 + path[808:],
            "noncanonical peer coordinate",
        )
        bits = files["bits"]
        reject("reversed commitments", "bits", bits[width:] + bits[:width])
        reject("short branch", "branch", path[:-1])
        reject("long branch", "branch", path + bytes(1))

    p, r = struct.unpack("<II", files["request"][:8])
    for i in range(p + r):
        flip(f"prompt {i + 1}" if i < p else f"label {i - p + 1}", "request", 8 + i * 4)
    reject("boundary", "request", struct.pack("<II", p + 1, r - 1) + files["request"][8:])
    if kind != "response":
        early = bytearray(files["request"])
        struct.pack_into("<I", early, 8 + 4 * p, 151645)
        reject("early end in response", "request", early, "first generated stop")
        reject(
            "absent end in response",
            "request",
            files["request"][:-4] + bytes(4),
            "first generated stop",
        )
        if kind in ("mlp", "rows", "aligned", "pair", "columns", "bundle", "six", "duo"):
            nw = 36 if compact else 38
            ids = struct.unpack("<" + "I" * (p + r), files["request"][8:])
            active = len({i // 16384 for i in ids[:-1]})
            prefix = 0
            if kind in ("rows", "aligned", "pair", "columns", "bundle", "six", "duo"):
                prefix = 20
                active = 0
                for j in range(20):
                    flip(f"input row sample {j}", "reduction", 16 * j)
                for j in range(nw):
                    flip(
                        f"common point {j}",
                        "reduction",
                        16 * (prefix + 14 * 9 + 84 + j),
                    )
            # Ten rounds, then 84 provisional W_down values. The ordinary
            # matrix values occur after the fourteenth round.
            offset = 16 * (prefix + 18 * 9 + 84 + nw - active)
            lanes = 21 if paired else 19
            assert len(files["reduction"]) == 16 * (prefix + 24 * 9 + 84 + 9 * lanes * panels + nw + low)
            if paired:
                for piece in range(9):
                    for lane in (19, 20):
                        flip(f"packed pair {piece} {lane}", "reduction", offset + 16 * (piece * lanes + lane))
            for k in range(3 * panels):
                if not compact:
                    flip(f"gate table {k}", "bits", base + (4 + k) * 256)
                flip(f"gate value {k}", "reduction", offset + 16 * 3 * lanes * k)
            for j in [0, 40, 83]:
                flip(f"down partial {j}", "reduction", 16 * (prefix + 10 * 9 + j))
        for j in range(1, low):
            if not compact:
                flip(f"additional commitment {j}", "bits", base + j * 256)
            flip(f"additional terminal {j}", "reduction", -16 * (j + 1))
    if bound:
        for j in range(27, p + r - 1, 27):
            flip(f"embedding at panel boundary {j}", "hints", j * 2048)
            flip(f"Q at panel boundary {j}", "hints", (p + r - 1 + j) * 2048)
        for panel in range(1, panels):
            start = offset + 16 * panel * 9 * lanes
            for lane in (19, 20):
                flip(f"panel {panel} final packed pair {lane}", "reduction", start + 16 * (8 * lanes + lane))
        reject(
            "extra end",
            "request",
            struct.pack("<II", p, r + 1) + files["request"][8:] + struct.pack("<I", 151645),
        )
        flip("last rotation", "model", 28 * 9216 + 4096 + 128 * (1 << (bound - 1).bit_length()) - 1)
    reject("negative ID", "request", files["request"][:-4] + b"\xff" * 4)
    for name, key, k in [
        ("schedule", schedule, 0),
        ("gain", "model", 0),
        ("layer register", "registered", 0),
        ("register tail", "registered", -1 if compact else 28 * 256),
        ("embedding", "hints", 0),
        ("first Q", "hints", (p + r - 1) * 2048),
        ("middle layer", "hints", len(files["hints"]) // 2),
        ("last down", "hints", -4 * r - 2),
        ("digits", "bits", base),
        ("sumcheck", "reduction", 0),
        (
            "main reduction",
            "reduction",
            320
            if kind in ("rows", "aligned", "pair", "columns", "bundle", "six", "duo")
            else (-32 if kind == "response" else -80),
        ),
        ("digit opening value", "reduction", -16),
        ("opening", "opening", 0),
    ]:
        flip(name, key, k)
    for i in range(r):
        flip(f"winner {i + 1}", "hints", -4 * (r - i))
    reject("noncanonical digit commitment", "bits", b"\xff" * 8 + files["bits"][8:])
    for key in ["request", "hints", "bits", "reduction", "opening"]:
        reject("appended " + key, key, files[key] + b"\0")
        reject("truncated " + key, key, files[key][:-1])
    print("rejected", count, "changed statements or packets")
