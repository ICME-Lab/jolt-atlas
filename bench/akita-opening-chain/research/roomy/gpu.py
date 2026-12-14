"""Measure two identical 64-position statements on the same H100.

Run on a fresh copy of the public package produced by pack.py as a non-root user.
The native configuration, pending spool and trusted key stay outside results/.
"""

import itertools
import json
import os
import re
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path as P
from probe import init_nvml, gpu_bytes, rss, sha, put_request

root = P.cwd()
job = root / "results"
kit = root / "kit"
keys = root / "keys"
vk = root / "public"
exe = root / "roomy"
seed = root / "public-seed.bin"
N = 8
ID = "41ac8e7543481ddc41c8e7d151473561821c7d126aca6973ef65489bfa8d5fe3"
sources = ["roomy", "new"]
manifest = json.loads((root / "manifest.json").read_text())
client = [sys.executable, "client.py"]
os.umask(0o077)
env = dict(
    os.environ,
    HOME=str(root / "home"),
    TMPDIR=str(root / "tmp"),
    CUDA_VISIBLE_DEVICES="0",
    RAYON_NUM_THREADS="4",
    RUST_MIN_STACK="67108864",
    PYTHONDONTWRITEBYTECODE="1",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
    PYTHONPATH=str(root),
)


def record(name, data):
    (job / (name + ".json")).write_text(
        json.dumps(data, sort_keys=True, indent=2) + "\n"
    )


def run(name, command, cwd=root):
    path = job / (name + ".log")
    high = peak = n = 0
    idle = mem = gpu_bytes()
    t = time.monotonic_ns()
    w = time.time_ns()
    with path.open("xb") as f:
        p = sp.Popen(command, env=env, cwd=cwd, stdout=f, stderr=sp.STDOUT)
        while p.poll() is None:
            mem = max(mem, gpu_bytes())
            a, b = rss(p.pid)
            peak = max(peak, a)
            high = max(high, b)
            n += 1
            time.sleep(0.005)
    elapsed = time.monotonic_ns() - t
    data = dict(
        exit=p.returncode,
        elapsed_ns=elapsed,
        samples=n,
        gpu_idle_B=idle,
        gpu_peak_B=mem,
        host_peak_rss_B=peak,
        max_individual_hwm_B=high,
    )
    record(name, data)
    print(name, round(elapsed / 1e9, 4), mem, peak, flush=True)
    if p.returncode:
        print(path.read_text(errors="replace")[-1700:], flush=True)
        raise RuntimeError(name)
    return path.read_text(errors="replace"), w


def releases(name, files, w):
    stamps = [max(f.stat().st_ctime_ns for f in group) for group in files]
    assert all(t > u for u, t in itertools.pairwise([w, *stamps]))
    spans = [t - u for u, t in itertools.pairwise(stamps)]
    record(
        name + "-releases",
        dict(
            release_ns=[s - w for s in stamps],
            spans_ns=spans,
            steady_positions_s=128 * len(spans) * 1e9 / sum(spans),
            steady_predictions_s=98 * len(spans) * 1e9 / sum(spans),
        ),
    )
    print(name, "steady positions/s", 128 * len(spans) * 1e9 / sum(spans), flush=True)


def native():
    ivk, isk = root / "ivk", root / "isk"
    opt = ["-public-weights", seed]
    log, _ = run(
        "commit",
        [
            root / "native/cp_commit",
            "-weights",
            "made-up-blocks",
            "-config",
            kit,
            "-M",
            "1",
            "-ivk",
            ivk,
            "-isk",
            isk,
            *opt,
        ],
    )
    assert re.search("(?m)^commitment ID: *" + ID, log)
    spool = root / "spool"
    (spool / "in").mkdir(parents=True)
    (spool / "out").mkdir()
    rows = []
    for b in range(N):
        group = []
        for case in sources:
            base = root / "inputs" / case
            slot = put_request(spool / "in", (base / "request").read_bytes(), b, N)
            group.append(
                (base, spool / "out" / (slot + ".proof"), spool / "out" / (slot + ".y"))
            )
        rows.append(group)
    _, w = run(
        "native",
        [
            root / "native/cp_prove",
            "-isk",
            isk,
            *opt,
            "-spool",
            spool,
            "-batch",
            "2",
            "-most-batches",
            str(N),
            "-in-step",
            "1",
        ],
    )
    groups = [[r[1] for r in g] for g in rows]
    assert len(list((spool / "out").glob("*.proof"))) == 2 * N
    assert all(
        group[0].stat().st_mtime_ns == group[1].stat().st_mtime_ns for group in groups
    )
    releases("native", groups, w)
    verified = []
    for b, group in enumerate(rows):
        for base, proof, y in group:
            cmd = [
                root / "native/cp_verify",
                kit,
                ivk,
                base / "request",
                y,
                proof,
                "-id",
                ID,
                "-j",
                "2",
            ]
            t = time.monotonic_ns()
            v = sp.run(cmd, env=env, stdout=sp.PIPE, stderr=sp.STDOUT)
            d = time.monotonic_ns() - t
            msg = v.stdout.decode(errors="replace")
            if (
                v.returncode
                or not re.search("(?m)^YES$", msg)
                or "status=0 claim=exact-match id=" + ID + " " not in msg
                or " r=15 e=64 T=64 " not in msg
                or " y=yes policy=exact-match " not in msg
            ):
                raise ValueError(msg[-900:])
            assert y.read_bytes() == (base / "answer").read_bytes()
            verified.append(
                dict(
                    batch=b,
                    case=base.name,
                    bytes=proof.stat().st_size,
                    y=int.from_bytes(y.read_bytes(), "little"),
                    proof_sha256=sha(proof),
                    verify_ns=d,
                )
            )
    record("native-checked", verified)
    print("verified native", len(verified), flush=True)


def ours():
    run("register", [exe, "register"], keys)
    assert sha(keys / "registered") == sha(vk / "registered")
    cases = list(manifest)
    for trial, series in (("cuda", sources * N), ("audit", cases)):
        jobs = []
        for i, case in enumerate(series):
            jobs.append(
                shutil.copytree(
                    root / "inputs" / case, root / trial / (str(i) + "-" + case)
                )
            )
        log, w = run(
            trial,
            [
                sys.executable,
                "model.py",
                "prove",
                exe,
                kit,
                keys,
                *jobs,
                "--device",
                "cuda",
                *(["--audit"] if trial == "audit" else []),
            ],
        )
        if trial == "cuda":
            releases(
                "cuda",
                [[f / "core" for f in jobs[i : i + 2]] for i in range(0, 2 * N, 2)],
                w,
            )
        logs = [r.split() for r in log.splitlines() if r.startswith("proof ")]
        stats = []
        for row, f, case in zip(logs, jobs, series, strict=True):
            info = manifest[case]
            assert row[1] == f.name and row[-3] == info["logits"]
            assert int(row[3]) == info["R"]
            for key in ["request", "answer", "bridges", "core"]:
                assert sha(f / key) == info[key + "_sha256"], (key, case)
            stats.append(
                dict(
                    case=case,
                    proof_B=sum((f / x).stat().st_size for x in ("bridges", "core")),
                    trace_ns=int(row[8]),
                    commit_ns=int(row[9]),
                    contraction_ns=int(row[10]),
                    send_ns=int(row[11]),
                    rest_ns=int(row[12]),
                    total_ns=int(row[13]),
                )
            )
        check, _ = run(trial + "-verify", [*client, exe, kit, vk, *jobs])
        times = [
            int(x.split()[1])
            for x in check.splitlines()
            if x.startswith("verified_ns ")
        ]
        assert check.count("accepted ") == len(series)
        for item, t in zip(stats, times, strict=True):
            item["verify_ns"] = t
        record(trial + "-checked", stats)
        print("verified", trial, len(stats), flush=True)
        if trial == "cuda":
            run("client-cold", [*client, exe, kit, vk, jobs[0]])
            (job / "packet").mkdir()
            for key in ("bridges", "core"):
                shutil.copyfile(jobs[0] / key, job / "packet" / key)


if __name__ == "__main__":
    assert os.geteuid() and __debug__
    for f in [job, root / "home", root / "tmp"]:
        f.mkdir()
    sp.run(["sha256sum", "-c", "inputs.sha256"], check=True, stdout=sp.DEVNULL)
    init_nvml()
    dev = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    assert "H100 80GB HBM3" in dev and "\n" not in dev
    fmt = "import torch,numpy,sys;print(sys.version.split()[0],torch.__version__,numpy.__version__,torch.cuda.is_available())"
    record(
        "machine",
        dict(
            device=dev,
            versions=sp.check_output(
                [sys.executable, "-c", fmt], env=env, text=True
            ).strip(),
            cores=os.cpu_count(),
            cpu=P("/sys/fs/cgroup/cpu.max").read_text().strip(),
            memory=P("/sys/fs/cgroup/memory.max").read_text().strip(),
            gpu_idle_B=gpu_bytes(),
            pairs=N,
        ),
    )
    # Do not lose either independent result if the other program fails.
    bad = []
    for action in (native, ours):
        try:
            action()
        except Exception as e:
            import traceback

            traceback.print_exc()
            bad.append(action.__name__)
    if bad:
        raise RuntimeError(bad)
    print("all checked", flush=True)
