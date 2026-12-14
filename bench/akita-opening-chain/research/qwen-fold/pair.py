"""Rebuild both branches from witnesses. Preserve the reference directory."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

exe, ref, keys, jp, en = (Path(p).resolve() for p in sys.argv[1:6])
kind = sys.argv[6] if len(sys.argv) > 6 else "pair"
assert kind in ("pair", "bundle", "duo")
schedule = "pair.akita" if kind == "pair" else "bundle.akita"
count = {"pair": 52, "bundle": 50, "duo": 48}[kind]
sides = ["left", "right"]

with TemporaryDirectory(dir=keys.parent) as tmp:
    tmp = Path(tmp)

    def prove(label, left, right, split, depth, dense=False, failure=None):
        path = tmp / label
        path.mkdir()
        for name in ["matrix.akita", "digit.akita", schedule, "registered", "model"]:
            shutil.copyfile(ref / name, path / name)
        env = dict(
            os.environ,
            AKITA_RESIDENT="1",
            AKITA_PARTIALS="reuse",
            AKITA_DIGIT_DEPTH=str(depth),
            AKITA_ROW_SPLIT=str(split),
        )
        if kind in ("duo", "bundle"):
            env["AKITA_DIGIT_FOLD"] = "stock" if label == "replay" else "packed"
            env["AKITA_WEIGHT_FOLD"] = "stock" if label == "replay" else "short"
        if dense:
            env.pop("AKITA_KEYS", None)
            for j in range(38):
                name = f"w{j:02}.i16"
                os.link(jp / name, path / name)
        else:
            env["AKITA_KEYS"] = str(keys)
        run = subprocess.run(
            [exe, "prove", kind, left, right],
            check=False,
            env=env,
            cwd=path,
            text=True,
            capture_output=True,
            timeout=240,
        )
        if failure is not None:
            if run.returncode != 1 or failure not in run.stderr or any((path / s).exists() for s in sides):
                raise RuntimeError((label, run.returncode, run.stderr))
            print(label, "fresh rejection before opening", run.stderr.splitlines()[-1], flush=True)
            return
        print(label, "split", split, "depth", depth, flush=True)
        print(run.stderr.strip(), flush=True)
        if (
            run.returncode
            or run.stderr.count("shared Metal row projection") != 1
            or run.stderr.count("pair shared 14 in-place weight folds") != 1
            or run.stderr.count(f"consumed {count} aligned partials") != 1
        ):
            raise RuntimeError((label, run.returncode))
        for name in ["bits", "opening"]:
            assert (path / "left" / name).read_bytes() == (path / "right" / name).read_bytes()
        saved = [(path / s / "branch").read_bytes() for s in sides]
        for slot, doc in enumerate([left, right]):
            reader = path / sides[slot]
            subprocess.run([exe, "verify", kind, doc / "request", str(slot)], cwd=reader, check=True)
            if label == "replay":
                for name in (
                    "bits",
                    "reduction",
                    "opening",
                    "branch",
                    "hints",
                    "model",
                    "registered",
                    schedule,
                    "request",
                ):
                    assert (ref / reader.name / name).read_bytes() == (reader / name).read_bytes(), name
            else:
                assert (ref / reader.name / "opening").read_bytes() != (reader / "opening").read_bytes()
            other = (path / sides[1 - slot] / "branch").read_bytes()
            (reader / "branch").write_bytes(other)
            bad = subprocess.run(
                [exe, "verify", kind, doc / "request", str(slot)],
                check=False,
                cwd=reader,
                capture_output=True,
                text=True,
            )
            assert bad.returncode == 1 and bad.stderr.startswith("Error: "), bad
            (reader / "branch").write_bytes(saved[slot])
        print(label, "both sibling swaps rejected", flush=True)

    prove("replay", jp, en, 5, 9)
    print("all replay files identical", flush=True)
    prove("reversed", en, jp, 7, 7, dense=True)
    prove("same", jp, jp, 8, 4)
    bad = tmp / "false"
    bad.mkdir()
    os.link(jp / "digits.i8", bad / "digits.i8")
    os.link(jp / "hints", bad / "hints")
    req = bytearray((jp / "request").read_bytes())
    req[12] ^= 1
    (bad / "request").write_bytes(req)
    prove("wrong input row", bad, en, 7, 7, failure="terminal identity")
    (bad / "request").write_bytes(req[:-4])
    prove("short peer", en, bad, 7, 7, failure="InvalidProof")
