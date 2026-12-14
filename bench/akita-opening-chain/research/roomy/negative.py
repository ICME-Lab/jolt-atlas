"""Bind the scalar claim, selected expert, product boundaries and every frame."""

import io
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from model import (
    Boundary,
    ModelWeights,
    PublicRows,
    frame,
    policy,
    read_exact,
    require,
    verify,
)


def flip(data, n):
    out = bytearray(data)
    out[n] ^= 1
    return bytes(out)


def check_packets(exe, kit, base, cases, folder):
    names = ["request", "answer", "core", "bridges"]
    raw = {k: (cases / "roomy" / k).read_bytes() for k in names}
    raw.update({k: (base / k).read_bytes() for k in ["joint.akita", "registered"]})
    for k, v in raw.items():
        (folder / k).write_bytes(v)

    def attempt(label, accept):
        try:
            verify(
                exe,
                kit,
                folder,
                folder,
                (folder / "request").read_bytes(),
                (folder / "answer").read_bytes(),
            )
        except (RuntimeError, ValueError, BrokenPipeError) as err:
            require(not accept, "false rejection " + label + " " + str(err))
            print("rejected", label, flush=True)
        else:
            require(accept, "false acceptance " + label)

    def change(label, k, v):
        require(v != raw[k], "identical")
        (folder / k).write_bytes(v)
        attempt(label, False)
        (folder / k).write_bytes(raw[k])

    attempt("positive", True)
    for label, pos in [
        ("prompt", 0),
        ("interior response", 132),
        ("first index", 256),
        ("length", 260),
    ]:
        change(label, "request", flip(raw["request"], pos))
    for k in ["answer", "registered", "joint.akita", "bridges"]:
        change(k, k, flip(raw[k], 2 if k == "bridges" else 0))
    b = raw["bridges"]
    for label, v in [
        ("winner", flip(b, -8)),
        ("narrow", b[:-1]),
        ("noncanonical", b"\0" + b[1:]),
        ("extra", b + b"x"),
    ]:
        change(label, "bridges", v)
    c = raw["core"]
    src = io.BytesIO(c)
    for label in ["gap commitment", "sumcheck", "opening"]:
        blob = frame(src)
        change(label, "core", flip(c, src.tell() - len(blob) // 2))
    change("extra proof", "core", c + b"x")
    change("short proof", "core", c[:-1])
    change("excessive length", "core", b"\xff" * 8 + c[8:])
    change("crossed job", "core", (cases / "example" / "core").read_bytes())
    attempt("restored", True)


def check_algebra(exe, kit, keys, case):
    p = policy(kit)
    weights = ModelWeights(p, "cpu", keys)
    actor = Boundary(p, weights, "cpu")
    req = (case / "request").read_bytes()
    answer = (case / "answer").read_bytes()
    public, _ = actor.run(req, answer)
    require(public == (case / "bridges").read_bytes(), "fresh model differs")
    for label in (
        "changed Q",
        "changed routed X",
        "wrong arithmetical projection",
        "wrong winning logit",
        "false id with fresh digits",
    ):
        prover = Boundary(p, PublicRows(p), "cpu")
        faulty = flip(public, 1) if label == "changed Q" else public
        if label == "wrong winning logit":
            faulty = flip(faulty, -8)
        if label == "false id with fresh digits":
            answer = flip(answer, 0)
            row = actor.logits[-1]
            fake = int.from_bytes(answer, "little")
            require(row[fake] < row.max(), "tied negative")
            faulty = faulty[:-8] + int(row[fake]).to_bytes(8, "little", signed=True)
        _, header = prover.run(req, answer, faulty)
        if label == "changed routed X":
            k = next(k for k in prover.records if k[0] == "Wdr")
            x, y = prover.records[k]
            replacement = x.copy()
            replacement[0, 0] += 1
            prover.records[k] = replacement, y
        with subprocess.Popen(
            [exe, "prove", "1"],
            cwd=keys,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            require(read_exact(proc.stdout, 5) == b"ready", "startup")
            proc.stdin.write(header)
            proc.stdin.write(actor.logits.tobytes())
            proc.stdin.flush()
            if label not in ("wrong winning logit", "false id with fresh digits"):
                challenge = read_exact(proc.stdout, 512 * 16)
                result = weights.project(challenge, False)
                if label == "wrong arithmetical projection":
                    result = flip(result, 0)
                proc.stdin.write(result)
                prover.send(proc.stdin)
                expected = "terminal equation"
            else:
                expected = (
                    "head logit"
                    if label == "wrong winning logit"
                    else "wrong greedy choice"
                )
            proc.stdin.close()
            msg = proc.stderr.read().decode()
            require(
                proc.wait() == 1 and expected in msg and not proc.stdout.read(),
                label + " " + msg,
            )
            print("rejected", label, expected, flush=True)


if __name__ == "__main__":
    exe, kit, keys, cases = (Path(x).absolute() for x in sys.argv[1:])
    torch.set_num_threads(4)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = root / "copy"
        dest.mkdir()
        check_packets(exe, kit, keys, cases, dest)
        bad = bytearray((keys / "matrix.i16").read_bytes())
        bad[0] ^= 1
        (root / "matrix.i16").write_bytes(bad)
        try:
            ModelWeights(policy(kit), "cpu", root)
        except ValueError as error:
            require("unexpected weight" in str(error), "wrong failure")
            print("rejected changed weights", flush=True)
        else:
            raise RuntimeError("changed weights accepted")
    check_algebra(exe, kit, keys, cases / "roomy")
