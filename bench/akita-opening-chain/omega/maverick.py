"""On a private temporary worker, prepare FlashProve's public Q4_K_XL model."""

import concurrent.futures as cf
import hashlib
import os
import shutil
import subprocess as sp
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path as Q

os.umask(0o077)
assert os.geteuid()
root = Q.cwd()
out = root / "gguf"
kit = root / "kits/model"
url = (
    "https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct-GGUF/resolve/"
    "41032e5471dd6ea5b349062d978626215d6c5bba/UD-Q4_K_XL/"
)
sizes = [49807659968, 49830263808, 49832905856, 49508645760, 33155199296]
files = [s.split() for s in Q("weights.sha256").read_text().splitlines() if s.strip()]
assert len(sizes) == len(files)
expected = {
    s.split()[1]: s.split()[0] for s in Q("expected.txt").read_text().splitlines()
}
start = time.monotonic()


def log(*a):
    print(round(time.monotonic() - start, 2), *a, flush=True)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure(path, digest):
    actual = checksum(path)
    log(path.name, actual, "match" if actual == digest else "differs")
    if actual != digest:
        raise ValueError(f"digest mismatch for {path.name}")


def part(job):
    name, length, lo, hi = job
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url + name, headers={"Range": f"bytes={lo}-{hi - 1}"}
            )
            with urllib.request.urlopen(req, timeout=75) as src:
                if (
                    src.status != 206
                    or src.headers.get("Content-Range")
                    != f"bytes {lo}-{hi - 1}/{length}"
                ):
                    raise ValueError("unexpected content range")
                with (out / (name + ".part")).open("r+b") as f:
                    f.seek(lo)
                    while lo < hi:
                        chunk = src.read(min(4 << 20, hi - lo))
                        if not chunk:
                            raise OSError("incomplete public shard")
                        f.write(chunk)
                        lo += len(chunk)
            return hi
        except (OSError, urllib.error.URLError) as e:
            if attempt == 7 or getattr(e, "code", 0) in (401, 403, 404):
                raise RuntimeError(
                    "public download failed with "
                    + str(getattr(e, "code", type(e).__name__))
                ) from None
            time.sleep(min(30, 2**attempt))


def download():
    out.mkdir(exist_ok=True)
    if (
        shutil.disk_usage(out).free
        < sum(
            size for (_, name), size in zip(files, sizes) if not (out / name).exists()
        )
        + 12_000_000_000
    ):
        raise RuntimeError("insufficient temporary disk")
    jobs = []
    for (_, name), size in zip(files, sizes):
        if (out / name).exists():
            continue
        p = out / (name + ".part")
        with p.open("xb") as f:
            f.truncate(size)
        for i in range(0, size, 1 << 30):
            jobs.append((name, size, i, min(size, i + (1 << 30))))
    with cf.ThreadPoolExecutor(12) as pool:
        futures = {pool.submit(part, j): j for j in jobs}
        downloaded = 0
        for f in cf.as_completed(futures):
            _, _, lo, _ = futures[f]
            downloaded += f.result() - lo
            if downloaded // 10**10 != (downloaded - (f.result() - lo)) // 10**10:
                log(
                    "download GB",
                    round(downloaded / 1e9, 2),
                    "MB/s",
                    round(downloaded / 1e6 / (time.monotonic() - start), 1),
                )

    def check(row):
        digest, name = row
        p = out / name
        if not p.exists():
            (out / (name + ".part")).rename(p)
        ensure(p, digest)
        # This declaration is only for these five checksummed public files.
        (out / (name + ".weights-are-public")).write_text(digest + "\n")

    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(check, files))


def run(*a):
    log("start", a[0], a[1])
    sp.run(a, check=True)
    log("complete", a[0], a[1])


def fit():
    kit.mkdir(exist_ok=True)
    sp.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import torch,numpy,gguf;print(torch.__version__,numpy.__version__,torch.cuda.get_device_name(0))",
        ],
        check=True,
    )
    sums = out / "wsums.txt"
    if not sums.exists():
        run(
            root / "weight_sums",
            "--eres",
            "10",
            "--threads",
            str(min(64, len(os.sched_getaffinity(0)))),
            "--out",
            sums,
            *[out / name for _, name in files],
        )
    ensure(sums, expected["model/wsums.txt"])
    (out / "fold.txt").write_text("eres 10\nqkrows asis\n")
    calib = root / "calibration_set.npy"
    ensure(calib, "a2ce04bd55b1b6fa2b9148744e087f5a2a484c1b3d525ea9fb2fc1ab8c6c2c02")
    if not Q("fit/words.json").is_file():
        run(
            sys.executable,
            "-B",
            "scales/calibrate.py",
            "--gguf",
            out,
            "--wsums",
            sums,
            "--tokens",
            calib,
            "--out",
            root / "fit",
            "--device",
            "cuda",
            "--eres",
            "10",
        )
    shutil.copyfile("kits/full/layout.txt", kit / "layout.txt")
    if not (kit / "KL.bin").exists():
        run(
            sys.executable,
            "-B",
            "scales/words_to_policy.py",
            "kits/full/policy.txt",
            "fit/words.json",
            sums,
            kit / "policy.txt",
            kit / "KL.bin",
        )
    ensure(kit / "KL.bin", expected["config/KL.bin"])
    if not (kit / "own_choices.req").is_file():
        run(
            sys.executable,
            "-B",
            "make_request.py",
            kit / "policy.txt",
            kit / "own_choices.req",
        )
    log("public model ready")


if __name__ == "__main__":
    if "download" in sys.argv:
        download()
    if "fit" in sys.argv:
        fit()
