"""Public inference verifier and CUDA prover for the pinned FlashProve kit.

Only this verifier constructs equations from the integer model. The Rust
driver accepts an internal pipe of reduced inputs, never a prover's X.
"""

import argparse
import hashlib
import io
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from integer_model import IntegerModel, SyntheticWeights
from layout import N, S, policy, tiles

ORDER = np.arange(N, dtype=np.uint8)
LIMIT = 512 * 2047 * 4095
SOURCE = "789c15a046847a06deb909192d0e3f2ec063e644aa44a3423efd60c6226a28cd"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read_exact(src, n):
    piece = src.read(n)
    require(len(piece) == n, "truncated record")
    return piece


def frame(src):
    head = read_exact(src, 8)
    size = int.from_bytes(head, "little")
    require(0 < size <= 2 << 20, "PCS frame length")
    return head + read_exact(src, size)


def products(value):
    """Unique signed byte width for this matrix of raw integers."""
    z = max(int(value.max()), ~int(value.min()))
    width = (z.bit_length() + 8) // 8
    return (
        bytes([width])
        + value.reshape(-1).view("u1").reshape(-1, 8)[:, :width].tobytes()
    )


def unpack(src, rows, cols, limit):
    w = read_exact(src, 1)[0]
    require(1 <= w <= 7, "noncanonical width")
    size = rows * cols
    raw = np.frombuffer(read_exact(src, size * w), dtype=np.uint8).reshape(size, w)
    out = np.empty((size, 8), dtype=np.uint8)
    out[:, :w] = raw
    out[:, w:] = (raw[:, w - 1 : w] >> 7) * 255
    y = out.view("<i8").reshape(rows, cols)
    z = max(int(y.max()), ~int(y.min()))
    require((z.bit_length() + 8) // 8 == w, "nonminimal width")
    require(
        int(y.min()) >= -limit and int(y.max()) <= limit,
        "raw integer outside model bound",
    )
    return torch.from_numpy(y)


class PublicRows(SyntheticWeights):
    def matrix(self, *args, **kwargs):
        raise RuntimeError("verifier cannot access weight matrices")


class ModelWeights(SyntheticWeights):
    """One registered source for the model and the two-limb contraction."""

    def __init__(self, p, device, folder):
        super().__init__(p, device)
        words = np.fromfile(Path(folder) / "matrix.i16", dtype="<i2")
        require(hashlib.sha256(words).hexdigest() == SOURCE, "unexpected weight file")
        data = torch.from_numpy(words.reshape(-1, S, S)).to(device)
        parts = {}
        for i, (key, j, k, _) in enumerate(tiles(p)):
            n = {"Wk": 256, "Wv": 256, "Wr": 4}.get(key[0], S)
            if key in parts:
                parts[key] = torch.cat((parts[key], data[i]), dim=int(k > 0))
            else:
                parts[key] = data[i, :n]
        self.parts = parts
        self.projection = (
            data.transpose(1, 2).contiguous().view(-1, S).to(torch.float64)
        )

    def matrix(self, name, layer=None, expert=None):
        return self.parts[name, layer, expert]

    def project(self, challenge, audit):
        limbs = np.frombuffer(challenge, dtype="<u4").reshape(S, 4)
        coeffs = torch.from_numpy(limbs.astype(np.float64)).to(self.device)
        result = (self.projection @ coeffs).to(torch.int64).cpu().numpy()
        if audit:
            # Four integer reductions, no floating-point intermediates.
            reference = self.projection.cpu().numpy().astype(np.int64) @ limbs.astype(
                np.int64
            )
            require(
                np.array_equal(result, reference),
                "projection differs from the exact dot products",
            )
        return result.tobytes()


class Boundary(IntegerModel):
    def _product(self, x, name, outputs, layer=None, expert=None):
        k = name, layer, expert
        require(k not in self.ops, "duplicate projection")
        if self.src is None:
            y = super()._product(x, name, outputs, layer, expert)
        elif name in ("Wh", "Wdr"):
            # The integer model adds Wdr in place to Wd. Wd already contains
            # that sum in the public stream, so no per-expert output is read.
            # Wh has no consumer except the top choice, checked in the proof.
            y = torch.zeros((len(x), outputs), dtype=torch.int64)
        else:
            limit = (
                self.parameters.smax * (1 << 15) * 4095 * 1024
                if name == "Wd"
                else LIMIT
            )
            y = unpack(self.src, len(x), outputs, limit)
        # Preserve the actual reference to Wd, so the in-place routed
        # addition in the original implementation is visible after the pass.
        self.ops[k] = x, y
        return y

    def run(self, request, answer, public=None):
        require(len(request) == 264 and len(answer) == 4, "statement length")
        ids = struct.unpack("<66I", request)
        first, end = ids[-2:]
        y = int.from_bytes(answer, "little")
        require(
            first < N and end == N and max(*ids[:N], y) < S,
            "outside the exact 64-position statement",
        )
        self.first = first
        targets = np.asarray([*ids[1:N], y], dtype="<u2")
        self.src = None if public is None else io.BytesIO(public)
        self.ops = {}
        self.routes = {}

        def note(kind, layer, v):
            if kind == "e_star":
                self.routes[layer] = v

        pred = self.extend(self.new_sequence(), list(ids[:N]), record=note)
        self.routes = {l: v.cpu().numpy() for l, v in self.routes.items()}
        # No verifier claims an output from the local dummy logits.
        if self.src is None:
            require(
                np.array_equal(pred.numpy()[first:], targets[first:]),
                "wrong supplied continuation",
            )
        pieces = io.BytesIO()
        self.records = {}
        for k, (x, v) in self.ops.items():
            a = x.cpu().numpy()
            z = None if k[0] == "Wdr" else v.cpu().numpy()
            if k[0] not in ("Wh", "Wdr") and self.src is None:
                pieces.write(products(z))
            self.records[k] = a, z
        self.ops.clear()
        if self.src is None:
            self.logits = self.records["Wh", None, None][1]
            winner = self.logits[np.arange(N), targets].copy()
            winner[:first] = 0
            pieces.write(winner[first:].tobytes())
            public = pieces.getvalue()
        else:
            winner = np.zeros(N, dtype="<i8")
            winner[first:] = np.frombuffer(
                read_exact(self.src, 8 * (N - first)), dtype="<i8"
            )
            require(self.src.read(1) == b"", "trailing bridges")
        dig = hashlib.sha3_256(request + answer)
        dig.update(public)
        header = dig.digest() + bytes([first]) + targets.tobytes() + winner.tobytes()
        return public, header

    def send(self, out):
        for key, j, k, tag in tiles(self.parameters):
            name, layer, expert = key
            if expert is None:
                rows = ORDER if name != "Wh" else ORDER[self.first :]
            else:
                rows = ORDER[self.routes[layer] == expert]
                if not len(rows):
                    require(key not in self.records, "empty expert")
                    out.write(struct.pack("<BBH", tag, 0, 0))
                    continue
            x, y = self.records[key]
            if name == "Wh":
                x = x[self.first :]
            require(x.shape[0] == len(rows), "noncanonical route")
            x = x[:, k : k + S]
            require(x.shape[1] == S, "input tile")
            skip = k or name in ("Wh", "Wdr")
            width = 0 if skip else min(S, y.shape[1] - j)
            out.write(struct.pack("<BBH", tag, len(rows), width))
            out.write(rows.tobytes())
            out.write(x.tobytes())
            if width:
                out.write(y[:, j : j + width].tobytes())
        self.records.clear()
        out.flush()


def verify(exe, kit, keys, folder, req, answer):
    # This process never loads the prover weight file or a proposed route.
    require((folder / "core").stat().st_size <= 3 * ((2 << 20) + 8), "proof length")
    require((folder / "bridges").stat().st_size <= (16 << 20), "bridge length")
    core = (folder / "core").read_bytes()
    src = io.BytesIO(core)
    for _ in range(3):
        frame(src)
    require(not src.read(1), "trailing proof")
    public = (folder / "bridges").read_bytes()
    p = policy(kit)
    model = Boundary(p, PublicRows(p), "cpu")
    _, header = model.run(req, answer, public)
    with subprocess.Popen(
        [exe, "check"], cwd=keys, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as driver:
        driver.stdin.write(header)
        driver.stdin.write(core)
        model.send(driver.stdin)
        driver.stdin.close()
        ok = driver.stdout.read()
        require(driver.wait() == 0 and ok == b"equations", "proof rejected")
    print(
        "accepted",
        folder.name,
        "positions",
        64,
        "predictions",
        64 - model.first,
        "last",
        int.from_bytes(answer, "little"),
        "core",
        len(core),
        "bridges",
        len(public),
        flush=True,
    )


def prove(exe, kit, keys, cases, device, audit=False):
    t0 = time.perf_counter_ns()
    p = policy(kit)
    params = ModelWeights(p, device, keys)
    model = Boundary(p, params, device)
    if device == "cuda":
        torch.cuda.synchronize()
    with subprocess.Popen(
        [exe, "prove", str(len(cases))],
        cwd=keys,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        require(read_exact(proc.stdout, 5) == b"ready", "prover setup")
        print("startup_ns", time.perf_counter_ns() - t0, flush=True)
        for folder in cases:
            before = time.perf_counter_ns()
            raw = (folder / "request").read_bytes()
            answer = (folder / "answer").read_bytes()
            public, header = model.run(raw, answer)
            trace = time.perf_counter_ns()
            proc.stdin.write(header)
            proc.stdin.write(model.logits.tobytes())
            proc.stdin.flush()
            point = read_exact(proc.stdout, S * 16)
            project = time.perf_counter_ns()
            projected = params.project(point, audit)
            projection_end = time.perf_counter_ns()
            proc.stdin.write(projected)
            model.send(proc.stdin)
            sent = time.perf_counter_ns()
            parts = [frame(proc.stdout) for _ in range(3)]
            wire = b"".join(parts)
            (folder / "bridges").write_bytes(public)
            (folder / "core").write_bytes(wire)
            done = time.perf_counter_ns()
            print(
                "proof",
                folder.name,
                model.first,
                64 - model.first,
                len(public),
                *(len(v) - 8 for v in parts),
                trace - before,
                project - trace,
                projection_end - project,
                sent - projection_end,
                done - sent,
                done - before,
                hashlib.sha256(model.logits[model.first :].tobytes()).hexdigest(),
                hashlib.sha256(public).hexdigest(),
                hashlib.sha256(wire).hexdigest(),
                flush=True,
            )
        proc.stdin.close()
        require(not proc.stdout.read() and proc.wait() == 0, "prover did not finish")
    if device == "cuda":
        print(
            "peak torch bytes",
            torch.cuda.max_memory_allocated(),
            torch.cuda.max_memory_reserved(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prove", "verify"])
    parser.add_argument("driver", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("keys", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        if args.action == "verify":
            for f in args.cases:
                verify(
                    args.driver.absolute(),
                    args.kit,
                    args.keys,
                    f,
                    (f / "request").read_bytes(),
                    (f / "answer").read_bytes(),
                )
        else:
            prove(
                args.driver.absolute(),
                args.kit,
                args.keys,
                args.cases,
                args.device,
                args.audit,
            )
    except (ValueError, RuntimeError, OSError) as error:
        print("rejected", error, file=sys.stderr)
        sys.exit(1)
