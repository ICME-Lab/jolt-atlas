"""Compare unmodified transport with Blosc over successive little-endian words.

This is a sizing experiment on local fixtures. Each transmitted Blosc frame
contains both lengths. The verifier continues to hash the original bytes.
"""

import csv
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import blosc
import numpy as np

METHODS = {
    "zstd": (blosc.NOSHUFFLE, False),
    "shuffle": (blosc.SHUFFLE, False),
    "bits": (blosc.BITSHUFFLE, False),
    "sign_bits": (blosc.BITSHUFFLE, True),
}
CHUNK = 1 << 23


def pack(data, method):
    shuffle, signed = METHODS[method]
    if signed:
        x = np.frombuffer(data, dtype="<i2")
        data = ((x << 1) ^ (x >> 15)).tobytes()
    return blosc.compress(data, typesize=2, clevel=1, shuffle=shuffle, cname="zstd")


def unpack(data, method):
    raw = blosc.decompress(data)
    if METHODS[method][1]:
        words = np.frombuffer(raw, dtype="<u2")
        raw = ((words >> 1) ^ (-(words & 1))).tobytes()
    return raw


def trial(source, method, dest):
    encoded = encoding = decoding = 0
    source_hash = hashlib.sha256()
    with source.open("rb") as src, dest.open("wb") as out:
        while raw := src.read(CHUNK):
            start = time.perf_counter_ns()
            packet = pack(raw, method)
            after = time.perf_counter_ns()
            restored = unpack(packet, method)
            final = time.perf_counter_ns()
            expected, _, sent = struct.unpack_from("<III", packet, 4)
            if expected != len(raw) or sent != len(packet) or raw != restored:
                raise RuntimeError("frame mismatch")
            encoding += after - start
            decoding += final - after
            encoded += sent
            source_hash.update(restored)
            out.write(restored)
    return encoded, encoding, decoding, source_hash.hexdigest()


def measure(root, exe, target):
    blosc.set_nthreads(4)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
    env.update(
        RAYON_NUM_THREADS="4",
        RUST_MIN_STACK="67108864",
        AKITA_BASIS="shared",
        AKITA_ATTN="metal",
    )
    print(blosc.__version__, blosc.clib_info("zstd"), CHUNK, flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp, target.open("w") as result:
        work = Path(tmp)
        table = csv.writer(result, lineterminator="\n")
        table.writerow(
            [
                "case",
                "T",
                "R",
                "method",
                "bridges_B",
                "escapes",
                "core_B",
                "transport_B",
                "encode_ns",
                "decode_ns",
                "hints_sha256",
            ]
        )
        for name in [
            "p54",
            "p216",
            "p1024",
            "pmax",
            "stop",
            "prefix",
            "wiki00",
            "wiki01",
            "wiki07",
            "wiki16",
            "wiki23",
        ]:
            panel = {"p54": "54", "p216": "216", "p1024": "1024", "pmax": "cover"}.get(
                name, "next"
            )
            base = root / "pnext" if panel == "next" else root / name
            src = base / name if panel == "next" else base
            for f in ("model", "joint.akita", "registered"):
                shutil.copyfile(base / f, work / f)
            for f in ("request", "bits", "reduction", "opening"):
                shutil.copyfile(src / f, work / f)
            p, r = struct.unpack_from("<II", (src / "request").read_bytes())
            n = p + r - 1
            size = (src / "hints").stat().st_size
            nex, extra = divmod(
                size - 2 * 1024 * n * 169 - (2 if panel == "cover" else 4) * r, 4
            )
            if extra or nex < 0:
                raise RuntimeError("noncanonical length")
            core = sum(
                (src / f).stat().st_size for f in ("bits", "reduction", "opening")
            )
            for method in METHODS:
                values = trial(src / "hints", method, work / "hints")
                table.writerow([name, n, r, method, size, nex, core, *values])
                result.flush()
                print(name, method, values[0], flush=True)
            status = subprocess.run(
                [exe, "verify", "six", "request"],
                check=False,
                env=dict(env, AKITA_PANELS=panel),
                cwd=work,
                text=True,
                capture_output=True,
            )
            if status.returncode or "accepted " not in status.stdout:
                raise RuntimeError((name, status.stdout, status.stderr[-500:]))
            print("verified", name, flush=True)


if __name__ == "__main__":
    measure(*(Path(p).absolute() for p in sys.argv[1:]))
