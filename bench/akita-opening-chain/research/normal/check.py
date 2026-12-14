"""Read the public files only. Check membership, splice and framing relations."""
import csv
import os
from pathlib import Path
from shutil import copytree
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

exe, first, other, results = (Path(p).resolve() for p in sys.argv[1:5])
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(AKITA_PANELS="54", AKITA_BASIS="shared", AKITA_ATTN="host", AKITA_STATE="1",
           RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864")
tests = []


def vary(k, label, alt):
    assert alt != files[k], (k, label)
    tests.append((k, label, alt))


def change(k, label, off):
    buf = bytearray(files[k])
    buf[off] ^= 1
    vary(k, label, buf)


def rejection(key, label, d, state):
    p = subprocess.run([exe, "verify", "six", "request"], cwd=d, text=True,
                       env=dict(env, AKITA_STATE=str(state)), capture_output=True)
    s = p.stderr
    if label == "control":
        assert not p.returncode and "accepted " in p.stdout and "verified 57 normalized states" in s
        return [key, label, "accepted", ""]
    assert p.returncode == 1 and "accepted " not in p.stdout and "panicked" not in s, (key, label, p)
    error = next(line for line in s.splitlines() if line.startswith("Error: "))
    return [key, label, "rejected", error[7:147]]


files = {f.name: f.read_bytes() for f in first.iterdir()}
for k in ("state", "products", "state-opening", "reduction", "opening"):
    size = len(files[k])
    for off in [0, size // 2, size - 1]:
        change(k, "flip_" + str(off), off)
    vary(k, "short", files[k][:-1])
    vary(k, "long", files[k] + b"\0")
    vary(k, "swap", (other / k).read_bytes())
    vary(k, "absent", None)
for k in ("registered", "model", "request", "hints", "bits", "joint.akita", "state-16.akita"):
    change(k, "flip", -1)
s = files["state"]
u = bytearray(s)
t = 4 * 65536
i = next(i for i in range(0, t, 4) if struct.unpack_from("<I", u, i)[0])
j = (i + 4) % t
for a, diff in [(i, -1), (j, 1)]:
    struct.pack_into("<I", u, a, struct.unpack_from("<I", u, a)[0] + diff)
vary("state", "preserve-count", u)
change("state", "square", t)
u = bytearray(s)
struct.pack_into("<Q", u, t, (1 << 56) + 1)
vary("state", "square-cap", u)
orig = []
for _ in range(57):
    t += 8 * 64
    for _ in range(2):
        n, = struct.unpack_from("<I", s, t)
        if n > 1:
            orig.append(t + 4)
        t += 4 + 4 * n
assert t + 256 == len(s)
off = orig[0]
for label, val in [("zero", 128), ("large", 0)]:
    u = bytearray(s)
    u[off] = val
    vary("state", label, u)
u = bytearray(s)
u[off+4:off+8] = u[off:off+4]
vary("state", "duplicate", u)
u = bytearray(s)
struct.pack_into("<I", u, off, (65536 << 8) + 129)
vary("state", "outside", u)
change("state", "commit", t)
change("products", "terminal", -16 * 171)
change("products", "tree-leaf", -16 * 171 - 16 * 38 - 2 * 16)
with TemporaryDirectory() as tmp, (results / "rejections.csv").open("w") as out:
    d = copytree(first, Path(tmp) / "packet")
    tab = csv.writer(out, lineterminator="\n")
    tab.writerow(["name", "case", "result", "reason"])
    tab.writerow(rejection("original", "control", d, 1))
    tab.writerow(rejection("encoding", "old-mode", d, 0))
    for k, name, val in tests:
        p = d / k
        if val is None:
            p.unlink()
        else:
            p.write_bytes(val)
        tab.writerow(rejection(k, name, d, 1))
        p.write_bytes(files[k])
    tab.writerow(rejection("restored", "control", d, 1))
print("two accepts and", 1 + len(tests), "rejections")
