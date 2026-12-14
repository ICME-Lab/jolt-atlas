"""Make new, internally consistent transcripts up to a single false relation.

Requires the prover directory created by trace.py, plan and register.
The directory holding a valid proof is never changed.
"""

import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

exe, root = (Path(p).resolve() for p in sys.argv[1:3])
req = (root / "request").read_bytes()
p, r = struct.unpack("<II", req[:8])
ids = np.frombuffer(req[8:], "<u4")
rows = p + r - 1
h = (root / "hints").read_bytes()
d = (root / "digits.i8").read_bytes()
kind = {1: "response", 4: "chat", 6: "six", 7: "mlp"}[len(d) >> 24]
if len(sys.argv) == 4:
    assert (sys.argv[3] in ("rows", "aligned", "columns") and kind == "mlp") or sys.argv[3] == kind == "six"
    kind = sys.argv[3]
n = 151936
with TemporaryDirectory(dir=root) as tmp:
    out = Path(tmp)
    for name in ["matrix.akita", "joint.akita", "registered", "model"] + [f"w{i:02}.i16" for i in range(38)]:
        os.link(root / name, out / name)

    if kind not in ("response", "columns", "six"):
        os.link(root / "digit.akita", out / "digit.akita")

    def reject(label, request, hints, digits, reason="terminal identity"):
        (out / "request").write_bytes(request)
        (out / "hints").write_bytes(hints)
        (out / "digits.i8").write_bytes(digits)
        res = subprocess.run(
            [exe, "prove", kind, "request"], cwd=out, check=False, capture_output=True, text=True
        )
        if (
            res.returncode != 1
            or not res.stderr.rstrip().endswith(f'Error: "{reason}"')
            or (out / "opening").exists()
        ):
            raise RuntimeError((label, res.returncode, res.stdout, res.stderr))
        print("fresh rejection", reason, label, flush=True)

    if kind in ("rows", "aligned", "columns", "six"):
        # Change only an input ID. The rest of the trace is the honest
        # execution for the original embedding. Test both block boundaries.
        for shift in [0, 7, 10]:
            alt = bytearray(req)
            index = 8 + 4
            old = struct.unpack_from("<I", req, index)[0]
            assert (old ^ (1 << shift)) < n
            struct.pack_into("<I", alt, index, old ^ (1 << shift))
            reject(f"input selection bit {shift}", alt, h, d)
        (out / "request").write_bytes(req)
    if kind in ("mlp", "rows", "aligned", "columns", "six"):
        start = (3 if kind == "six" else 4) << 24
        if kind == "six":
            # Change one binary limb at a time without leaving the four-symbol alphabet.
            # The pairs include both shift sizes, and the last row of layer 27.
            for tile, pair, bit, row in (
                (0, 0, 0, 0),
                (1, 0, 1, min(256, 28 * rows - 1)),
                (1, 1, 0, min(512, 28 * rows - 1)),
                (2, 1, 1, 28 * rows - 1),
            ):
                piece, pos = divmod(row, 256)
                index = start + (tile << 24) + ((21 * piece + 19 + pair) << 18) + pos * 1024
                alt = bytearray(d)
                alt[index] ^= (1 << bit)
                assert -4 <= struct.unpack_from("b", alt, index)[0] < 0
                reject(f"high limb {4*tile+2*pair+bit} row {row}", req, h, alt)
            alt = bytearray(d)
            alt[start + (19 << 18)] = 0
            reject("quaternary overflow inside octal", req, h, alt, "gate alphabet")
            alt = bytearray(d)
            alt[start + (63 << 18)] = 1
            reject("unused gate lane", req, h, alt, "unused gate lanes")
            alt = bytearray(d)
            alt[28*42*rows*1024] ^= 1
            reject("first head limb in dense layout", req, h, alt)
            alt = bytearray(d)
            alt[start-1] = 1
            reject("dense low padding", req, h, alt)
        cells = np.frombuffer(d, np.int8, offset=start).reshape(3, 64, 256, 1024)
        # Perturb one redundant distance without changing G, A or J.
        g = cells[0, :19, 0].astype(np.int64) + 4
        j = int(np.flatnonzero(g[1] < 4)[0])
        for name, slot in [("gate complementary distance", 5), ("gate integer carry", 16)]:
            alt = bytearray(d)
            index = start + (slot << 18) + j
            alt[index] ^= 1
            reject(name, req, h, alt)
        # Both spellings of zero have exactly the same decoded values.
        # Prove this distinct but valid witness from scratch.
        zeros = (g[1] == 0) & (g[2] == 0) & (g[3] == 0) & (g[4] == 0)
        j = int(np.flatnonzero(zeros)[0])
        alt = bytearray(d)
        alt[start + j] ^= 1
        (out / "digits.i8").write_bytes(alt)
        subprocess.run([exe, "prove", kind, "request"], cwd=out, check=True)
        subprocess.run([exe, "verify", kind, "request"], cwd=out, check=True)
        assert (out / "bits").read_bytes() != (root / "bits").read_bytes()
        print("accepted a different witness for the same zero gate", flush=True)
        sys.exit(0)
    # Leave every bridge and every layer claim unchanged. Only the selected
    # input row in the tied table is now wrong.
    alt = bytearray(req)
    alt[8] ^= 1
    reject("prompt selection", alt, h, d)

    # Raise the claimed top score by one Q10 unit. Increment every true gap
    # accordingly. Every candidate relation and nonnegativity still holds.
    # Only the extra read of the selected gap enforces the real winner.
    at = (3 << 24) if kind != "response" else 28 * 54 * rows * 1024
    stop = at + 149 * r * 9 * 1024
    a = np.frombuffer(d[at:stop], np.int8).reshape(149, r, 9, 1024).copy()
    wins = np.frombuffer(h[-4 * r :], "<i4").copy()
    digits = a[:, -1, :, :].astype(np.int64) + 4
    gaps = (digits * (8 ** np.arange(9))[None, :, None]).sum(axis=1).ravel()
    pos = ids[-1]
    assert gaps[pos] == ((int(wins[-1]) + 512) // 1024) * 1024 + 511 - int(wins[-1])
    wins[-1] += 1024
    gaps[:n] += 1024
    assert gaps.max() < 2**27 and gaps[pos] >= 1024
    for j in range(9):
        a[:, -1, j, :] = ((gaps.reshape(149, 1024) >> (3 * j)) & 7) - 4
    reject("inflated maximum", req, h[: -4 * r] + wins.tobytes(), d[:at] + a.tobytes() + d[stop:])

    if kind != "response":
        # These cells are in range and do not enter any linear relation.
        # Opposite errors would cancel under a plain sum of the tails.
        pair = bytearray(d)
        for j, v in ((1, 1), (2, 255)):
            end = (j << 24) - 1
            assert pair[end] == 0
            pair[end] = v
        reject("opposite nonzero padding cells", req, h, pair)
