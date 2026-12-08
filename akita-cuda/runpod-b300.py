#!/usr/bin/env python3
"""Run the prebuilt Akita Stage 1–3 benchmark under the Runpod supervisor."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import uuid

ROOT = Path(__file__).resolve().parent
BITZ = ROOT.parent / "world-bitz-cuda"
BINARY = ROOT / "build/sm_103/sumcheck-check"
COMMITMENT_BINARY = ROOT / "build/sm_103/commitment-check"
COMMITMENT_FILES = ("oracle.akcommit", "workload.akcommit", "binding.akcommit")


def preflight_connection():
    for command in ("runpodctl", "ssh"):
        if not shutil.which(command):
            raise SystemExit(f"Missing {command}")
    key = Path.home() / ".runpod/ssh/runpodctl-ssh-key"
    if not os.access(key, os.R_OK):
        raise SystemExit(f"Cannot read SSH key: {key}")


def preflight(binary, fixtures):
    try:
        with binary.open("rb") as source:
            header = source.read(20)
    except FileNotFoundError:
        raise SystemExit(f"Build the B300 executable first: {binary}") from None
    if header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\x3e\x00":
        raise SystemExit(f"Expected a Linux x86-64 executable: {binary}")

    if fixtures:
        for name in COMMITMENT_FILES:
            path = fixtures / name
            if not path.is_file():
                raise SystemExit(f"Missing commitment fixture: {path}")


def worker(digest, witness_log2, replays, range_benchmark=False, commitment=False, commitment_limbs=False,
           commitment_fold_limbs=False):
    binary = COMMITMENT_BINARY.name if commitment else BINARY.name
    script = f"""#!/usr/bin/env bash
set -euo pipefail
printf '%s  {binary}\\n' {shlex.quote(digest)} | sha256sum -c -
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
printf 'GPU: %s\\n' "$gpu"
[[ "$gpu" == *B300* && "$gpu" != *$'\\n'* ]]
nvidia-smi
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/nvidia/lib64:${{LD_LIBRARY_PATH:-}}"
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)
if (( ${{driver%%.*}} < 610 )); then
    compat=/usr/local/cuda-13.3/compat
    test -r "$compat/libcuda.so.1"
    export LD_LIBRARY_PATH="$compat:$LD_LIBRARY_PATH"
fi
printf '\\n=== Proof checks ===\\n'
./{binary}
"""
    if commitment:
        command = ("--bench-fold-limbs" if commitment_fold_limbs else
                   "--bench-limbs" if commitment_limbs else "--bench-catalog")
        return script + f"""./commitment-check --oracle oracle.akcommit
./commitment-check --binding-oracle binding.akcommit
./commitment-check {command} workload.akcommit {replays}
"""
    if range_benchmark:
        return script + "./sumcheck-check --bench-range\n"
    return script + f"""printf '\\n=== Factored weights ===\\n'
./sumcheck-check --bench {witness_log2} {replays} factored
printf '\\n=== Dense weights ===\\n'
./sumcheck-check --bench {witness_log2} {replays} dense
"""


def prepare_payload(run_dir, binary, fixtures, witness_log2, replays, range_benchmark, pod_id, minutes,
                    commitment_limbs=False, commitment_fold_limbs=False):
    run_dir.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    script = run_dir / "worker.sh"
    script.write_text(worker(digest, witness_log2, replays, range_benchmark, bool(fixtures), commitment_limbs,
                             commitment_fold_limbs))
    with tarfile.open(run_dir / "payload.tar.gz", "w:gz", compresslevel=1) as bundle:
        bundle.add(script, arcname="worker.sh")
        bundle.add(binary, arcname=binary.name)
        if fixtures:
            for name in COMMITMENT_FILES:
                bundle.add(fixtures / name, arcname=name)
    (run_dir / "manifest.json").write_text(json.dumps({
        "binary_sha256": digest,
        "pod_id": pod_id,
        "minutes": minutes,
        "witness_log2": witness_log2,
        "replays": replays,
        "range_benchmark": range_benchmark,
        "commitment": bool(fixtures),
        "commitment_limbs": commitment_limbs,
        "commitment_fold_limbs": commitment_fold_limbs,
    }, indent=2) + "\n")


def workload():
    run_dir = Path(os.environ["BITZ_RUN_DIR"])
    pod_id = os.environ["BITZ_POD_ID"]
    deadline = float(os.environ["BITZ_RENTAL_DEADLINE"])
    # Leave time for a final log fetch before the supervisor stops the Pod.
    work_deadline = deadline - 30
    bitz = runpy.run_path(str(BITZ / "runpod-b300.py"))
    ssh = bitz["ssh_command"](pod_id, run_dir, min(work_deadline, time.monotonic() + 180))
    remote = "/tmp/akita-bench-" + uuid.uuid4().hex

    def remaining(end, cap):
        seconds = end - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("Akita benchmark deadline reached")
        return min(seconds, cap)

    for attempt in range(2):
        # A failed SSH stream may leave files on the Pod. Use a fresh remote
        # directory for the retry so a former transfer cannot affect this one.
        if attempt:
            remote = "/tmp/akita-bench-" + uuid.uuid4().hex
        upload = f"umask 077; mkdir -p {remote} && tar -xzf - -C {remote}"
        try:
            with (run_dir / "payload.tar.gz").open("rb") as payload:
                subprocess.run([*ssh, upload], stdin=payload, check=True,
                               timeout=remaining(work_deadline, 45))
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt:
                raise
            print("Retrying compressed benchmark transfer", flush=True)
            ssh = bitz["ssh_command"](pod_id, run_dir, min(work_deadline, time.monotonic() + 20))

    # The benchmark and its log survive an SSH disconnect. Publish exit status
    # only after the log is complete, then let the local supervisor stop the Pod.
    seconds = max(1, int(remaining(work_deadline, 3600)))
    command = (f"timeout --kill-after=5s {seconds}s bash worker.sh >bench.log 2>&1; "
               'printf "%s\\n" "$?" >status.tmp; mv status.tmp status')
    start = (f"cd {remote} && if mkdir started 2>/dev/null; then "
             f"nohup bash -c {shlex.quote(command)} </dev/null >/dev/null 2>&1 & fi")
    try:
        subprocess.run([*ssh, start], check=True, timeout=remaining(work_deadline, 12))
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        # An SSH response can be lost after the worker starts. The marker makes
        # a retry safe while the original worker remains on the Pod.
        ssh = bitz["ssh_command"](pod_id, run_dir, min(work_deadline, time.monotonic() + 20))
        subprocess.run([*ssh, start], check=True, timeout=remaining(work_deadline, 12))

    snapshot = (f"cd {remote} || exit; "
                "printf '%s\\n' \"$(cat status 2>/dev/null || printf running)\"; "
                "if test -f bench.log; then cat bench.log; fi")
    while time.monotonic() < deadline - 5:
        try:
            data = subprocess.check_output([*ssh, snapshot], timeout=remaining(deadline - 5, 10))
            status, separator, log = data.partition(b"\n")
            if not separator or (status != b"running" and not status.isdigit()):
                raise ValueError("Invalid remote status record")
            partial = run_dir / "benchmark.log.partial"
            partial.write_bytes(log)
            partial.replace(run_dir / "benchmark.log")
            if status != b"running":
                print(f"Akita benchmark exited with {status.decode()}. Log: {run_dir / 'benchmark.log'}",
                      flush=True)
                return int(status)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as error:
            print(f"Retrying log collection: {error}", flush=True)
            try:
                ssh = bitz["ssh_command"](pod_id, run_dir,
                                          min(deadline - 5, time.monotonic() + 10))
            except RuntimeError:
                pass
        time.sleep(2)
    print("Akita benchmark deadline reached. Collected log is retained.", flush=True)
    return 124


def main():
    if "AKITA_B300_WORKLOAD" in os.environ:
        return workload()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check local prerequisites without starting a Pod")
    parser.add_argument("--pod-id", help="existing stopped B300 Pod")
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--witness-log2", type=int, default=20)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--range-benchmark", action="store_true")
    parser.add_argument("--commitment-fixtures", type=Path)
    limb_modes = parser.add_mutually_exclusive_group()
    limb_modes.add_argument("--commitment-limbs", action="store_true", help="compare root commitment limb splitting")
    limb_modes.add_argument("--commitment-fold-limbs", action="store_true", help="compare first fold commitment limb splitting")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepared", action="store_true", help="use an existing prepared payload")
    parser.add_argument("run_dir", type=Path, nargs="?")
    args = parser.parse_args()
    if not (1 < args.minutes <= 60 and 12 <= args.witness_log2 <= 32 and 0 < args.replays < 2**32):
        parser.error("expected minutes in (1, 60], witness log2 in [12, 32], and positive uint32 replays")
    if args.commitment_fixtures and (args.range_benchmark or args.replays > 100):
        parser.error("commitment fixtures require their own benchmark and at most 100 samples")
    if (args.commitment_limbs or args.commitment_fold_limbs) and not args.commitment_fixtures:
        parser.error("commitment limb comparisons require --commitment-fixtures")
    if sum((args.prepare_only, args.prepared, args.check)) > 1:
        parser.error("use only one of --check, --prepare-only, and --prepared")
    if args.prepared and (args.commitment_fixtures or args.range_benchmark):
        parser.error("the prepared payload already selects the workload")
    if not args.check and (args.run_dir is None or not (args.prepare_only or args.pod_id)):
        parser.error("provide a run directory and an existing Pod, or use --check / --prepare-only")
    binary = COMMITMENT_BINARY if args.commitment_fixtures else BINARY
    if not args.prepared:
        preflight(binary, args.commitment_fixtures)
    if args.check:
        preflight_connection()
        print(f"Local prerequisites ready: {binary}")
        return 0
    run_dir = args.run_dir.resolve()
    if not args.prepare_only:
        preflight_connection()
    if args.prepared:
        if (run_dir / "runpod.log").exists():
            parser.error("the prepared run directory already has a Runpod log")
        if not (run_dir / "payload.tar.gz").is_file() or not (run_dir / "manifest.json").is_file():
            parser.error("the prepared run directory is missing its payload or manifest")
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["pod_id"] = args.pod_id
        manifest["minutes"] = args.minutes
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        prepare_payload(run_dir, binary, args.commitment_fixtures, args.witness_log2, args.replays,
                        args.range_benchmark, args.pod_id, args.minutes, args.commitment_limbs,
                        args.commitment_fold_limbs)
    if args.prepare_only:
        print(f"Prepared payload: {run_dir / 'payload.tar.gz'}")
        return 0
    subprocess.run(["runpodctl", "user"], check=True, stdout=subprocess.DEVNULL, timeout=15)
    return subprocess.call([
        sys.executable, str(BITZ / "runpod-run.py"), "--pod-id", args.pod_id,
        "--minutes", str(args.minutes), str(run_dir), str(Path(__file__).resolve()),
    ], env={**os.environ, "AKITA_B300_WORKLOAD": "1"})


if __name__ == "__main__":
    raise SystemExit(main())
