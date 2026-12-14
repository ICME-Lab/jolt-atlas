"""Replay the existing Qwen3 segment on exactly the published panel requests."""
import csv
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

exe, checkpoint, root, out = (Path(p).resolve() for p in sys.argv[1:])
export = Path(__file__).resolve().parents[2] / "qwen3_segment_input.py"
with (out / "layers.csv").open("x") as dest, TemporaryDirectory() as temp:
    log = csv.writer(dest, lineterminator="\n")
    log.writerow(["case", "op", "request_sha256", "statement_B", "proof_B", "result"])
    for name in ("p54", "p216", "p1024"):
        request = (root / name / "request").read_bytes()
        p, r = struct.unpack_from("<II", request)
        tokens = struct.unpack(f"<{p+r}I", request[8:])[:-1]
        source = Path(temp) / "first"
        subprocess.run([sys.executable, export, checkpoint, source, "--compact-nonlinear", *map(str, tokens)], check=True)
        with source.open("rb") as stream:
            assert stream.read(8) == b"QWEN3S13"
        public = out / name
        args = ["--size"]
        if name != "p1024":
            public.mkdir()
            args = ["--save", public / "statement", public / "proof"]
        res = subprocess.run([exe, source, *args], check=True, text=True, capture_output=True)
        print(name, res.stdout, flush=True)
        info = name, args[0], hashlib.sha256(request).hexdigest()
        if name == "p1024":
            log.writerow([*info, "", "", res.stdout.strip().splitlines()[-1]])
            continue
        data = (public / "proof").read_bytes()
        statement = (public / "statement").read_bytes()
        assert statement[:8] == b"QW18PUBL"
        log.writerow([*info, len(statement), len(data), res.stdout.strip().splitlines()[-1]])
        assert sorted(p.name for p in public.iterdir()) == ["proof", "statement"]
        mutated = Path(temp) / "changed"
        for case, pos in (("verify", None), ("first-half", len(data)//4), ("last", len(data)-1)):
            if pos is not None:
                changed = bytearray(data)
                changed[pos] ^= 1
                mutated.write_bytes(changed)
            result = subprocess.run([exe, "statement", "--verify", "proof" if pos is None else mutated],
                                    cwd=public, capture_output=True, text=True)
            status = result.returncode
            assert "panicked" not in result.stderr
            if pos is None:
                assert status == 0 and "verified from public statement and proof" in result.stdout
            else:
                assert status == 1 and "verified" not in result.stdout
            log.writerow([name, case, info[2], len(statement), len(data), "accepted" if not status else "rejected"])
        dest.flush()
