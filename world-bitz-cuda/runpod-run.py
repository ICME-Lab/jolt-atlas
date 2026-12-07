#!/usr/bin/env python3
"""Run a benchmark under a detached, local Runpod supervisor."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid


STOPPED = {"STOPPED", "EXITED"}


def pod_state(response):
    return (response.get("runtimeStatus") or response.get("desiredStatus", "")).upper()


def pod(cli, *args, timeout=15):
    try:
        result = subprocess.run(
            [cli, "pod", *args, "--output", "json"],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise subprocess.SubprocessError(f"Pod {args[0]} timed out after {timeout:g}s") from None
    if result.returncode:
        message = (result.stderr or result.stdout).strip()
        if not message:
            message = f"exit status {result.returncode}"
        raise subprocess.SubprocessError(f"Pod {args[0]} failed: {message}")
    return json.loads(result.stdout)


def find_pod(cli, name):
    # A create request can reach Runpod even when the response is lost.
    for attempt in range(6):
        try:
            for item in pod(cli, "list", "--all", "--name", name):
                if item["name"] == name:
                    return item["id"]
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            print(f"Pod lookup failed: {error}", flush=True)
            if attempt == 5:
                raise
        if attempt < 5:
            time.sleep(5)
    return None


def stop_pod(cli, pod_id):
    while True:
        try:
            pod(cli, "stop", pod_id)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            print(f"Stop request failed for {pod_id}: {error}", flush=True)
        deadline = time.monotonic() + 30
        try:
            while True:
                response = pod(cli, "get", pod_id)
                state = pod_state(response)
                if state in STOPPED | {"TERMINATED"}:
                    print(f"Pod {pod_id}: {state.lower()}", flush=True)
                    return
                if time.monotonic() >= deadline:
                    break
                time.sleep(2)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            print(f"Status check failed for {pod_id}: {error}", flush=True)
        time.sleep(5)


def supervise(args, cli):
    name = f"bitz-bench-{uuid.uuid4().hex[:16]}"
    deadline = time.monotonic() + args.minutes * 60
    pod_id = None
    if args.pod_id:
        state = pod_state(pod(cli, "get", args.pod_id))
        if state not in STOPPED:
            raise SystemExit(f"Pod {args.pod_id} must be stopped before starting it (status: {state})")
    try:
        timeout = min(45, args.minutes * 60)
        if args.pod_id:
            pod_id = args.pod_id
            print(f"Starting existing Pod {pod_id}", flush=True)
            pod(cli, "start", pod_id, timeout=timeout)
        else:
            print(f"Creating {name}", flush=True)
            pod_id = pod(cli, "create", *args.create, "--name", name, timeout=timeout)["id"]
            print(f"Created Pod {pod_id}", flush=True)
        with subprocess.Popen(
            [str(args.workload)],
            env={
                **os.environ,
                "BITZ_POD_ID": pod_id,
                "BITZ_RUN_DIR": str(args.run_dir),
                "BITZ_RENTAL_DEADLINE": str(deadline),
            },
            start_new_session=True,
        ) as workload:
            try:
                status = workload.wait(timeout=max(0, deadline - time.monotonic()))
                print(f"Workload exited with status {status}", flush=True)
                return status
            except subprocess.TimeoutExpired:
                print("Rental time limit reached", flush=True)
                os.killpg(workload.pid, signal.SIGKILL)
                return 124
    finally:
        pod_id = pod_id or find_pod(cli, name)
        if pod_id:
            stop_pod(cli, pod_id)
        else:
            print(f"No Pod found with name {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--pod-id", help="restart this stopped Pod and stop it after the run")
    parser.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("workload", type=Path)
    parser.add_argument("create", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.workload = args.workload.resolve()
    args.create = args.create[1:] if args.create[:1] == ["--"] else args.create
    if not 0 < args.minutes <= 60:
        parser.error("--minutes must be greater than zero and at most 60")
    if not args.workload.is_file() or not os.access(args.workload, os.X_OK):
        parser.error("workload must be an executable file")
    if args.pod_id and args.create:
        parser.error("provide either --pod-id or Pod creation flags")
    if not args.pod_id and (not args.create or any(
        flag.split("=")[0] in {"--name", "--wait", "--wait-for", "--output", "-o"}
        for flag in args.create
    )):
        parser.error("provide Pod creation flags without name, wait or output flags")
    cli = shutil.which("runpodctl")
    if not cli:
        parser.error("runpodctl is required")
    if args.supervise:
        return supervise(args, cli)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(Path(__file__).resolve()), "--supervise",
        "--minutes", str(args.minutes),
    ]
    if args.pod_id:
        command += ["--pod-id", args.pod_id]
    command += [str(args.run_dir), str(args.workload), "--", *args.create]
    if sys.platform == "darwin":
        command = ["/usr/bin/caffeinate", "-i", *command]
    log = args.run_dir / "runpod.log"
    with log.open("xb") as output:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    print(f"Detached process {process.pid}. Log: {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
