"""Build marked Q10 proofs, then replay them in two independent verifier processes.

The prover-only controls deliberately change the representation of a zero,
or substitute a false quotient / high word before generating the transcript.
"""
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile


short = sys.argv[1] == "windows"
if short:
    del sys.argv[1]
    from quarter import windows, pack

here = Path(__file__).resolve().parent
gpu, stock, pages, root, qa, work, out = map(lambda s: Path(s).resolve(), sys.argv[1:])
clean = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
clean.update(RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864")
checks = []
edits = {}
examples = [
    ("linearall", "p54", "zero", ""),
    ("paired", "p54-jp", "zero", ""),
    ("chunked", "p1001", "zero", "zero"),
    ("cutall", "p1001", "zero", "zero"),
    ("linearall", "p54", "wrong", ""),
    ("paired", "p54-jp", "wrong", ""),
    ("chunked", "p1001", "wrong", ""),
    ("cutall", "p1001", "", "wrong"),
]


if short:
    examples = [
        ("compact", "p54", "zero", ""),
        ("windowall", "p54-jp", "zero", ""),
        ("compactall", "p1001", "zero", "zero"),
        ("window", "p1001", "zero", "zero"),
        ("compact", "p54", "wrong", ""),
        ("windowall", "p54-jp", "wrong", ""),
        ("compactall", "p1001", "", "wrong"),
        ("window", "p1001", "wrong", ""),
        ("stage", "p1001", "zero", "zero"),
        ("scoresall", "p1001", "zero", "zero"),
        ("stage", "p1001", "", "wrong"),
        ("scoresall", "p1001", "wrong", ""),
    ]


def replay(d, mode, case, change, expected):
    panel, count = {"p54": ("54", 17), "p54-jp": ("54", 11), "p1001": ("prefix", 1001)}[case]
    env = dict(clean, AKITA_QA=mode, AKITA_STATE="1", AKITA_ATTN="host",
               AKITA_BASIS="shared", AKITA_PANELS=panel, AKITA_PUBLIC_SETUP="prefix",
               AKITA_QA_READER="terminal", AKITA_DIGIT_READER="terminal")
    for name, binary in (("stock", stock), ("pages", pages)):
        setting = dict(env, AKITA_PAGES="on") if name == "pages" else env
        task = subprocess.run([binary, "verify", "six", "request"], env=setting, cwd=d,
                              capture_output=True, text=True, timeout=90)
        s = task.stdout + task.stderr
        assert task.returncode >= 0 and "panicked" not in s, (change, s[-400:])
        assert (task.returncode == 0) == expected, (mode, case, change, name, s[-450:])
        if expected:
            assert f"accepted {count} greedy prediction(s), 28 layers, 151936 candidates each" in s
            assert "verified 448 attention heads" in s and "verified 57 normalized" in s
        checks.append([mode, case, change, name, "accepted" if expected else "rejected"])


def test(valid, mode, case, slack):
    base = qa / mode / case / "public"
    control = {p.name: p.read_bytes() for p in base.iterdir()}
    got = {p.name: p.read_bytes() for p in valid.iterdir()}
    assert got.keys() == control.keys()
    for name in ("model", "registered", "request", "bits", "hints", "joint.akita"):
        assert got[name] == control[name]
    q, h = got["qa"], got["state"]
    assert len(control["qa"]) == 256 and len(q) > 256 and len(q) % 4 == 0
    marks = struct.unpack(f"<{(len(q)-256)//4}I", q[:-256])
    assert len(marks) > 1 and list(marks) == sorted(set(marks)) and all(a % 4 == 3 for a in marks)
    flag = 114 * 128 + 48 * 16
    if short:
        t = 1024 if case == "p1001" else 64
        mask, end, hi, _, _, carries = windows(h, t)
        old, end0, hi0, _, _, prior = windows(control["state"], t)
        assert carries-prior == int(bool(slack))
        assert len(h)-hi == len(control["state"])-hi0 == 1532
        assert h[end:hi] == control["state"][end0:hi0]
    else:
        assert len(h) == len(control["state"]) == 69884
        old, mask = control["state"], h
    assert mask == old[:flag] + bytes([old[flag] + int(bool(slack))]) + old[flag+1:] if short else (
        h[flag]-old[flag] == int(bool(slack)))
    for f in got:
        if got[f] != control[f]:
            edits[f"{mode}/{case}/public/{f}"] = got[f]
    with tempfile.TemporaryDirectory() as folder:
        d = shutil.copytree(valid, Path(folder) / "public")
        replay(d, mode, case, "honest", True)
        for label, data in [
            ("missing support", q[-256:]),
            ("drop first", q[4:]),
            ("repeat first", q[:4]+q),
            ("reverse first two", q[4:8]+q[:4]+q[8:]),
            ("invalid class", bytes([q[0]^3])+q[1:]),
            ("different class", bytes([q[0]^2])+q[1:]),
            ("invalid layer", q[:-256]+bytes.fromhex("ffffffff")+q[-256:]),
            ("misaligned", q[1:]),
            ("ordinary commitment", q[:-256]+control["qa"]),
        ]:
            (d/"qa").write_bytes(data)
            replay(d, mode, case, label, False)
        (d/"qa").write_bytes(q)
        for label, data in [("omit digit", 1), ("relocate digit", 3), ("allocate extra", 2)] if slack else []:
            flags = mask[:flag]+bytes([mask[flag]^data])+mask[flag+1:]
            (d/"state").write_bytes(pack(flags)+h[end:] if short else flags)
            replay(d, mode, case, label, False)
        (d/"state").write_bytes(h)
        replay(d, mode, case, "restored", True)
    return len(marks), len(q), hashlib.sha256(q).hexdigest(), hashlib.sha256(h).hexdigest()


if gpu.name == "replay":
    with tempfile.TemporaryDirectory() as tmp:
        saved = {}
        for mode, case, gap, slack in examples:
            if "wrong" in (gap, slack):
                continue
            dst = Path(tmp)/mode/case/"public"
            shutil.copytree(qa/mode/case/"public", dst)
            saved[mode, case] = (dst, slack)
        with tarfile.open(out/"exceptions.tar.xz") as tar:
            for entry in tar:
                mode, case, sub, name = Path(entry.name).parts
                assert entry.isfile() and sub == "public" and name not in (".", "..")
                dst = saved[mode, case][0]/name
                assert dst.is_file() and not dst.is_symlink()
                dst.write_bytes(tar.extractfile(entry).read())
        # Deliberate wrong witnesses share the scheme and case of a valid packet.
        with (out/"exceptions.csv").open() as stream:
            valid = [r for r in csv.DictReader(stream) if r["outcome"] == "verified"]
        expected = {(r["scheme"], r["case"]): r for r in valid}
        assert len(valid) == len(expected) and expected.keys() == saved.keys()
        for (mode, case), (dst, slack) in saved.items():
            row = expected[mode, case]
            values = tuple(row[k] for k in ("marks", "qa_B", "qa_sha256", "state_sha256"))
            assert tuple(map(str, test(dst, mode, case, slack))) == values
    assert checks == list(csv.reader((out/"restored.csv").open()))[1:]
    print(len(saved), "marked examples restored", len(checks), "checks")
    sys.exit(0)

out.mkdir(exist_ok=True, parents=True)
rows = []
for mode, case, gap, slack in examples:
    trial = work / f"{mode}-{case}-{gap}-{slack}"
    fail = "wrong" in (gap, slack)
    log = trial / case / "infer.log"
    if not log.exists():
        shutil.copytree(qa / mode / "keys", trial / "keys")
        env = dict(clean, AKITA_HOLD="full")
        if gap:
            env["AKITA_GAP_EXAMPLE"] = gap
        if slack:
            env["AKITA_SLACK_EXAMPLE"] = slack
        cmd = [sys.executable, here/"compare.py", gpu, root, trial, trial/"results", mode, case]
        job = subprocess.run(cmd, env=env, capture_output=True, text=True)
        (trial/"driver.log").write_text(job.stdout+job.stderr)
        assert (job.returncode == 0) != fail, (mode, case, job.stderr[-600:])
    data = log.read_text()
    if gap:
        assert "gap overlap marks " in data
    if fail:
        assert not (trial/case/"verify.log").exists() and "panicked" not in data
        reason = re.search(r"(qa|high|residual) terminal equation", data)
        assert reason, (mode, case, data[-500:])
        rows.append([mode, case, gap, slack, "prover rejected", reason[0], "", "", "", ""])
    else:
        assert "accepted" in (trial/case/"verify.log").read_text()
        res = test(trial/case/"public", mode, case, slack)
        assert f"gap overlap marks {res[0]}\n" in data
        rows.append([mode, case, gap, slack, "verified", "", *res])
    print(*rows[-1][:8], flush=True)

with (out/"exceptions.csv").open("x") as dst:
    w = csv.writer(dst, lineterminator="\n")
    w.writerow("scheme case gap slack outcome first_mismatch marks qa_B qa_sha256 state_sha256".split())
    w.writerows(rows)
with (out/"restored.csv").open("x") as dst:
    w = csv.writer(dst, lineterminator="\n")
    w.writerow("scheme case change reader result".split())
    w.writerows(checks)
with tarfile.open(out/"exceptions.tar.xz", "x:xz", preset=3) as tar:
    for key, value in sorted(edits.items()):
        entry = tarfile.TarInfo(key)
        entry.size = len(value)
        tar.addfile(entry, io.BytesIO(value))
with tarfile.open(out/"exceptions.tar.xz") as tar:
    assert tar.getnames() == sorted(edits)
    for key, value in edits.items():
        assert tar.extractfile(key).read() == value
print(len(rows), "fresh controls", len(checks), "public replays")
