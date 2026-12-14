"""Independent head checks from public QKV and a challenge-point output evaluation."""

import csv
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def execute(exe, folder, action, extra=(), reject=False):
    cmd = [exe, action, *extra]
    if not reject:
        cmd = ["/usr/bin/time", "-l", *cmd]
    r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, check=False)
    if reject:
        if (
            r.returncode != 1
            or "Error: " not in r.stderr
            or "verified projection" in r.stdout
        ):
            raise RuntimeError((r.returncode, r.stdout, r.stderr))
        print("rejected", action, *extra, r.stderr.strip().splitlines()[-1], flush=True)
        return None
    if (
        r.returncode
        or ("verified projection" if action == "verify" else "packet ") not in r.stdout
    ):
        raise RuntimeError((r.returncode, r.stdout, r.stderr[:400]))
    sec = re.search(r"([0-9.]+) real", r.stderr)
    mem = re.search(r"(\d+)  peak memory footprint", r.stderr)
    return r.stdout, [sec[1], mem[1]]


def trial(exe, folder, keys, target):
    os.environ["RAYON_NUM_THREADS"] = "4"
    os.environ["RUST_MIN_STACK"] = "67108864"
    with TemporaryDirectory() as tmp, (target / "head.csv").open("w") as dst:
        base = Path(tmp)
        pv = base / "prover"
        vf = base / "verifier"
        pv.mkdir()
        vf.mkdir()
        for path in (pv, vf):
            shutil.copyfile(keys / "joint.akita", path / "joint.akita")
        shutil.copyfile(keys / "base.akita", pv / "base.akita")
        out = csv.writer(dst, lineterminator="\n")
        out.writerow(
            [
                "case",
                "side_B",
                "first_B",
                "second_B",
                "value_B",
                "reduction_B",
                "opening_B",
                "packet_B",
                "generate_ns",
                "prepare_ns",
                "reduce_ns",
                "open_ns",
                "prove_s",
                "prove_B",
                "verify_s",
                "verify_B",
                "input_sha256",
                "reference_sha256",
                "packet_sha256",
            ]
        )
        for file in sorted(folder.iterdir()):
            x = file.read_bytes()
            data = x[: 64 + 12 * 1024 * 128]
            reference = x[len(data) :]
            assert len(reference) == 4 * 1024 * 128
            (pv / "input").write_bytes(data)
            (pv / "reference").write_bytes(reference)
            log, pr = execute(exe, pv, "prove")
            packet = (pv / "packet").read_bytes()
            (vf / "packet").write_bytes(packet)
            (vf / "input").write_bytes(data)
            assert {p.name for p in vf.iterdir()} == {"packet", "joint.akita", "input"}
            _, vr = execute(exe, vf, "verify")
            fields = re.findall(r"^(?:packet|intervals) ([0-9 ]+)$", log, re.MULTILINE)
            numbers = [int(n) for row in fields for n in row.split()]
            assert (
                len(numbers) == 11
                and numbers[6] == len(packet) == sum(numbers[:6]) + 24
            )
            out.writerow(
                [
                    file.name,
                    *numbers,
                    *pr,
                    *vr,
                    *[hashlib.sha256(q).hexdigest() for q in (data, reference, packet)],
                ]
            )
            dst.flush()
            print("verified", file.name, len(packet), *pr, *vr, flush=True)
            if file.name == "wiki00-27-15":
                (target / "head.bin").write_bytes(packet)
        if not any((target / "head.bin").read_bytes()):
            raise RuntimeError("missing reference proof")

        def change(name, sample, i):
            s = bytearray(sample)
            s[i] ^= 1
            (vf / name).write_bytes(s)
            print("changed", name, i, end=" ", flush=True)
            execute(exe, vf, "verify", reject=True)
            (vf / name).write_bytes(sample)

        for i in (1, 64 + 4 * 128, 64 + 4 * 1024 * 128, 64 + 8 * 1024 * 128):
            change("input", data, i)
        pos = 0
        for _ in range(6):
            n = struct.unpack_from("<I", packet, pos)[0]
            change("packet", packet, pos + 4 + n // 2)
            pos += 4 + n
        for suffix in (packet[:-1], packet + b"x"):
            (vf / "packet").write_bytes(suffix)
            execute(exe, vf, "verify", reject=True)
        (vf / "packet").write_bytes(packet)
        change("joint.akita", (vf / "joint.akita").read_bytes(), -1)
        execute(exe, vf, "verify")
        for bad in [
            "maximum",
            "quotient",
            "denominator",
            "slack",
            "underflow",
            "output",
            "count",
            "hist",
            "evaluation",
        ]:
            (pv / "packet").unlink(missing_ok=True)
            execute(exe, pv, "prove", (bad,), reject=True)
            assert not (pv / "packet").exists()
        print("restored public verification and all negative checks passed")


if __name__ == "__main__":
    trial(*(Path(s).absolute() for s in sys.argv[1:]))
