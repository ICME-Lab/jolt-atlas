"""One non-root service comparison on public data. Start in the directory built by build.sh."""

import argparse
import ctypes as ct
import hashlib
import itertools
import json
import os
import re
import secrets
import shutil
import struct
import subprocess as sp
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path as Q

root = Q.cwd()
os.umask(0o077)
parser = argparse.ArgumentParser()
parser.add_argument("kind", choices=["small", "full", "model"])
parser.add_argument("--batches", type=int, default=3)
parser.add_argument("--batch", type=int, default=24)
parser.add_argument("--step", type=int, default=6)
parser.add_argument("--tag", default="service")
parser.add_argument("--verify-only", action="store_true")
parser.add_argument("--only", choices=["native", "akita", "commit"])
parser.add_argument("--unseen", action="store_true", help="Use distinct held-out Maverick prompts, Akita first")
parser.add_argument("--serial-control", action="store_true", help="Also measure the original serial Akita build in serial/")
parser.add_argument("--workers", type=int, default=6)
args = parser.parse_args()
assert os.geteuid() and 1 <= args.batch <= 64 and 1 <= args.batches <= 16
assert 1 <= args.step <= min(16, args.batch)
if args.unseen:
    assert args.kind == "model" and args.batch * args.batches <= 120
if args.serial_control:
    assert args.unseen and not args.only and (root / "serial/cp_prove").is_file()
small = args.kind == "small"
work = root / args.kind
work.mkdir(exist_ok=True)
job = work / args.tag
job.mkdir(exist_ok=args.verify_only)
kit = root / "kits" / args.kind
config = work / "config"
ivk, isk = work / "ivk", work / "isk"
seed = root / "public-seed.bin"
for d in ["home", "tmp"]:
    (work / d).mkdir(exist_ok=True)
env = dict(
    os.environ,
    HOME=str(work / "home"),
    TMPDIR=str(work / "tmp"),
    CUDA_VISIBLE_DEVICES="0",
    RAYON_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)
programs = ["akita", "native"] if args.unseen else ["native", "akita"]
if args.only:
    programs = [args.only]
if args.serial_control:
    programs.append("serial")
req = (kit / "own_choices.req").read_bytes()
tokens = len(req) // 4 - 2
assert tokens == (64 if small else 1024)
next_only = struct.pack("<II", tokens - 1, tokens)
datafile = "unseen.bin" if args.unseen else "validation.bin"
validation = (root / datafile).read_bytes() if args.kind == "model" else None
if validation is not None:
    expected_hash = (
        "83d4194a1cc7e20661b6bc0860e052dba5a92e18f05f1ba331b6f174beccf5bf"
        if args.unseen else
        "1ce1c8f4a9fe120ad8ecc4afb147208ce3bc7b65679d04af5289dab2a7d27e15"
    )
    assert hashlib.sha256(validation).hexdigest() == expected_hash


def index(batch, request):
    return batch * args.batch + request if args.unseen else request


def prompt(i):
    if args.unseen:
        return validation[4100 * i : 4100 * i + 4096] + next_only
    if not i:
        return req
    if validation is not None:
        return validation[4100 * (i - 1) : 4100 * i - 4] + next_only
    b = bytearray(req)
    struct.pack_into("<I", b, 4, 90 + i)
    b[-8:] = next_only
    return bytes(b)


def save(name, value):
    text = json.dumps(value, separators=(",", ":"), sort_keys=True)
    (job / (name + ".json")).write_text(text + "\n")
    print(name, text, flush=True)


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def put_request(folder, data, index, count):
    # The spool sorts pending names. Keep the batch contents equal across runs
    # without ever reusing request nonces.
    while True:
        contents = data + secrets.token_bytes(32)
        digest = hashlib.sha256(b"p258-spool-req-1" + contents).digest()
        if digest[0] * count // 256 == index:
            (folder / (digest.hex() + ".req")).write_bytes(contents)
            return digest.hex()


class GpuMemory(ct.Structure):
    _fields_ = [(k, ct.c_ulonglong) for k in ("total", "free", "used")]


def init_nvml():
    global nv, gpu
    nv = ct.CDLL("libnvidia-ml.so.1")
    gpu = ct.c_void_p()
    assert (
        nv.nvmlInit_v2() == 0
        and nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(gpu)) == 0
    )


def gpu_bytes():
    mem = GpuMemory()
    assert nv.nvmlDeviceGetMemoryInfo(gpu, ct.byref(mem)) == 0
    return mem.used


def rss(pid):
    # The closed front end and cp_verify may start child processes.
    p = Q("/proc") / str(pid)
    try:
        s = (p / "status").read_text()
        current = re.search(r"VmRSS:\s*(\d+)", s)
        peak = re.search(r"VmHWM:\s*(\d+)", s)
        children = (p / "task" / str(pid) / "children").read_text().split()
    except OSError:
        return 0, 0
    live, high = (
        1024 * int(current[1]) if current else 0,
        1024 * int(peak[1]) if peak else 0,
    )
    for child in children:
        v, h = rss(child)
        live += v
        high = max(high, h)
    return live, high


def run(name, cmd, releases=None):
    before = peak = gpu_bytes()
    high = samples = host = 0
    max_probe_s = 0.0
    edges = []
    started = time.monotonic()
    log = job / (name + ".log")
    with log.open("xb") as logf:
        proc = sp.Popen(cmd, env=env, stdout=logf, stderr=sp.STDOUT)
        while proc.poll() is None:
            before_probe = time.monotonic()
            peak = max(peak, gpu_bytes())
            if samples % 4 == 0:
                cur, hi = rss(proc.pid)
                host = max(host, cur)
                high = max(high, hi)
            max_probe_s = max(max_probe_s, time.monotonic() - before_probe)
            if releases:
                while len(edges) < len(releases) and releases[len(edges)].is_file():
                    now = time.monotonic() - started
                    edges.append(now)
                    print(name, "batch", len(edges), round(now, 3), flush=True)
            time.sleep(0.01)
            samples += 1
    elapsed = time.monotonic() - started
    while releases and len(edges) < len(releases) and releases[len(edges)].is_file():
        edges.append(elapsed)
    intervals = [round(b - a, 6) for a, b in itertools.pairwise(edges)]
    metrics = {
        "exit": proc.returncode,
        "elapsed_s": round(elapsed, 6),
        "gpu_start_bytes": before,
        "gpu_peak_bytes": peak,
        "host_peak_rss_bytes": host,
        "largest_process_hwm_bytes": high,
        "samples": samples,
        "maximum_memory_probe_s": max_probe_s,
        "release_s": edges,
        "steady_s": intervals,
    }
    if intervals:
        metrics["steady_tokens_per_second"] = (
            tokens * args.batch * len(intervals) / sum(intervals)
        )
    save(name, metrics)
    if proc.returncode:
        print(log.read_text(errors="replace")[-1700:], flush=True)
        raise RuntimeError(f"{name} failed with {proc.returncode}")
    return log


def commit():
    if not config.is_dir():
        config.mkdir()
        for f in ["KL.bin", "policy.txt", "layout.txt"]:
            shutil.copyfile(kit / f, config / f)
    for f in ["KL.bin", "policy.txt", "layout.txt"]:
        assert sha(kit / f) == sha(config / f)
    if (work / "ID").exists():
        assert (ivk / "key.bin").exists() and (isk / "isk.txt").exists()
        return
    assert not ivk.exists() and not isk.exists()
    weights = root / "gguf" if args.kind == "model" else "made-up-blocks"
    log = run(
        "commit",
        [
            root / "native/cp_commit",
            "-weights",
            weights,
            "-config",
            config,
            "-M",
            "1",
            "-ivk",
            ivk,
            "-isk",
            isk,
            "-public-weights",
            seed,
        ],
    )
    ident = re.search(r"(?m)^commitment ID: *([a-f0-9]{64})", log.read_text())
    assert ident
    (work / "ID").write_text(ident[1] + "\n")


def serve(side):
    spool = job / side
    spool.mkdir()
    inputs = spool / "in"
    inputs.mkdir()
    (spool / "out").mkdir()
    names = []
    releases = []
    for b in range(args.batches):
        batch = []
        for i in range(args.batch):
            slot = put_request(inputs, prompt(index(b, i)), b, args.batches)
            batch.append(slot)
            names.append([slot, b, i])
        releases.append(spool / "out" / (max(batch) + ".proof"))
    (job / (side + ".index")).write_text(json.dumps(names))
    cmd = [
        root / side / "cp_prove",
        "-isk",
        isk,
        "-public-weights",
        seed,
        "-spool",
        spool,
        "-batch",
        str(args.batch),
        "-most-batches",
        str(args.batches),
        "-in-step",
        str(args.step),
    ]
    if not small:
        cmd += ["-memory", "lean,tensor-rooms=8"]
    log = run(side, cmd, releases)
    for line in log.read_text(errors="replace").splitlines():
        if "AKITA-OMEGA" in line:
            print(line, flush=True)
    assert len(list((spool / "out").glob("*.proof"))) == len(names)
    # The service marks a batch with one mtime. Its last ctime is the release
    # used by the upstream driver/measure_rate.py.
    if args.unseen:
        groups = {}
        for name, b, _ in names:
            st = (spool / "out" / (name + ".proof")).stat()
            groups.setdefault(st.st_mtime_ns, []).append([b, st.st_ctime_ns])
        ordered = sorted(groups.values(), key=lambda g: min(t for _, t in g))
        assert len(ordered) == args.batches
        release = []
        for b, group in enumerate(ordered):
            assert len(group) == args.batch and {j for j, _ in group} == {b}
            times = [t for _, t in group]
            assert not release or min(times) > release[-1][2]
            release.append([len(times), min(times), max(times)])
        save(side + "-releases", release)


def verify(side, key, request, y, proof, negative=False):
    first, end = struct.unpack_from("<II", request.read_bytes(), 4 * tokens)
    assert 0 <= first < end == tokens
    claim = "next-token" if first + 1 == end else "exact-match"
    cmd = [
        root / side / "cp_verify",
        config,
        ivk,
        request,
        y,
        proof,
        "-id",
        ident,
        "-j",
        "2",
    ]
    t = time.monotonic()
    r = sp.run(cmd, env=env, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=600, check=False)
    elapsed = time.monotonic() - t
    log = r.stdout.decode(errors="replace")
    (job / "verify" / (key + ".log")).write_text(log)
    if negative:
        if r.returncode != 1 or "NO:" not in log:
            raise RuntimeError(
                f"{key}: expected refusal, status {r.returncode}, {log[-500:]}"
            )
    elif (
        r.returncode
        or not re.search(r"(?m)^YES$", log)
        or f"status=0 claim={claim} id={ident} " not in log
        or f" r={first} e={end} T={tokens} " not in log
        or " y=yes policy=exact-match " not in log
    ):
        raise RuntimeError(f"{key}: verify status {r.returncode}, {log[-620:]}")
    if (
        not negative
        and side in ("akita", "serial")
        and "protocol=akita-omega-v1 overall-bits=unassessed" not in log
    ):
        raise RuntimeError("wrong verifier build")
    return elapsed, log


def validate(side):
    data = json.loads((job / (side + ".index")).read_text())

    def one(row):
        name, b, i = row
        fp = job / side / "out" / name
        key = f"{side}-{b}-{i}"
        which = index(b, i)
        q = job / "verify" / f"req-{which}.req"
        assert q.read_bytes() == prompt(which)
        y = fp.with_suffix(".y")
        proof = fp.with_suffix(".proof")
        passed, _log = verify(side, key, q, y, proof)
        return {
            "batch": b,
            "request": i,
            "status": 0,
            "seconds": round(passed, 6),
            "proof_bytes": proof.stat().st_size,
            "proof_sha256": sha(proof),
            "y": struct.unpack("<I", y.read_bytes())[0],
        }

    with ThreadPoolExecutor(args.workers) as workers:
        records = list(workers.map(one, data))
    (job / (side + "-proofs.json")).write_text(json.dumps(records) + "\n")
    save(
        side + "-verified",
        {
            "yes": len(records),
            "mean_bytes": sum(x["proof_bytes"] for x in records) / len(records),
            "mean_verification_s": sum(x["seconds"] for x in records) / len(records),
        },
    )
    return records


def locate(data):
    # Fixed 32-word commitment, then 6 x 128 partial sums. Honest unused planes are zero.
    zero = bytes(256)
    hits = []
    for match in re.finditer(rb"(?=(..." + bytes(5) + rb"))", data, re.DOTALL):
        i = match.start()
        n = int.from_bytes(data[i : i + 8], "little")
        if not 22000 < n <= 262144 or i + 8 + n > len(data):
            continue
        j = i + 8 + 256 + 96 * 8
        if all(data[j + d * 1024 : j + d * 1024 + 256] == zero for d in range(12)):
            hits.append((i, n))
    assert len(hits) == 1, hits[:10]
    return hits[0]


def mutations():
    case = job / "verify"
    pairs = json.loads((job / "akita.index").read_text())
    where = lambda j: job / "akita" / "out" / pairs[j][0]
    y, q = where(0).with_suffix(".y"), case / "req-0.req"
    original = where(0).with_suffix(".proof")
    data = original.read_bytes()
    pos, n = locate(data)
    p = pos + 8
    cuts = {
        "payload": p,
        "shared-table": p + 256,
        "private-table": p + 256 + 6144,
        "path": p + 256 + 12288,
        "range": p + 256 + 12288 + 192,
        "opening": p + n - 1,
    }

    def flip(b, i):
        return b[:i] + bytes([b[i] ^ 1]) + b[i + 1 :]

    changes = [
        (label, flip(data, i), None, None)
        for label, i in cuts.items()
        if small or label == "opening"
    ]
    changes.append(("missing", data[:pos] + bytes(8) + data[p + n :], None, None))
    if small:
        changes += [
            ("changed-y", None, flip(y.read_bytes(), 0), None),
            ("changed-request", None, None, flip(q.read_bytes(), 4)),
        ]
    if len(pairs) > 1:
        donor = where(1).with_suffix(".proof").read_bytes()
        i, size = locate(donor)
        changes.append(
            (
                "substituted",
                data[:pos] + donor[i : i + 8 + size] + data[p + n :],
                None,
                None,
            )
        )

    def check(change):
        label, b, answer, req = change

        def alter(v, default):
            if v is None:
                return default
            out = case / (label + default.suffix)
            out.write_bytes(v)
            return out

        files = alter(req, q), alter(answer, y), alter(b, original)
        _, log = verify("akita", "negative-" + label, *files, negative=True)
        for f in files:
            if f not in (q, y, original):
                f.unlink()
        return label, next(
            (l for l in log.splitlines() if "refused by" in l), log.splitlines()[-1]
        )

    with ThreadPoolExecutor(args.workers) as workers:
        save("negative", dict(workers.map(check, changes)))


if not args.verify_only:
    init_nvml()
    commit()
    if args.kind == "model":
        expected = {
            s.split()[1]: s.split()[0]
            for s in Q("expected.txt").read_text().splitlines()
        }
        evidence = {
            "commitment-id": (work / "ID").read_text().strip(),
            "ivk/key.bin": sha(ivk / "key.bin"),
            "ivk/leaf/0.bin": sha(ivk / "leaf/0.bin"),
            "config/KL.bin": sha(config / "KL.bin"),
            "model/wsums.txt": sha(root / "gguf/wsums.txt"),
        }
        save("anchors", evidence)
        assert evidence == expected
    if args.only == "commit":
        raise SystemExit(0)
    for side in programs:
        serve(side)
ident = (work / "ID").read_text().strip()
assert re.fullmatch(r"[a-f0-9]{64}", ident)
(job / "verify").mkdir(exist_ok=True)
for i in range(args.batch * args.batches if args.unseen else args.batch):
    (job / "verify" / f"req-{i}.req").write_bytes(prompt(i))
records = {side: validate(side) for side in programs}
if len(records) >= 2:
    for side in programs:
        assert [x["y"] for x in records["native"]] == [x["y"] for x in records[side]]
    if args.unseen:
        n = args.batches * args.batch
        assert len(set(prompt(i) for i in range(n))) == n
        hits = sum(
            row["y"] == struct.unpack_from("<I", validation, 4100 * i + 4096)[0]
            for i, row in enumerate(records["akita"])
        )
        save("heldout", {"prompt_count": n, "hits": hits, "data_sha256": expected_hash})
    elif validation is not None:
        hits = sum(
            int(
                row["y"]
                == struct.unpack_from("<I", validation, 4100 * row["request"] - 4)[0]
            )
            for row in records["akita"]
            if row["batch"] == 0 and row["request"]
        )
        save("heldout", {"prompt_count": args.batch - 1, "hits": hits})
    save(
        "comparison",
        {
            "ident": ident,
            "paired": len(records["native"]),
            "answers_identical": True,
            "first_y": records["akita"][0]["y"],
            "tokens": tokens,
            "batch": args.batch,
            "step": args.step,
            "batches": args.batches,
            "model": args.kind,
            "request_sha256": hashlib.sha256(prompt(0)).hexdigest(),
        },
    )
if "akita" in records:
    mutations()
print("COMPLETE", args.kind, args.tag, flush=True)
