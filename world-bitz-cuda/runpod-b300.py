#!/usr/bin/env python3
"""Upload the prepared GKR campaign, run it on a B300 and collect results."""

import ipaddress
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


def ssh_command(pod_id, run_dir, deadline):
    key = Path.home() / ".runpod/ssh/runpodctl-ssh-key"
    if not key.is_file():
        raise FileNotFoundError(key)
    last_error = "SSH port is not ready"
    while time.monotonic() < deadline:
        try:
            detail = json.loads(subprocess.check_output(
                ["runpodctl", "pod", "get", pod_id, "--output", "json"], timeout=12,
            ))
            info = detail.get("ssh") or {}
            address = ipaddress.IPv4Address(info["ip"])
            port = int(info["port"])
            if not 0 < port <= 65535:
                raise ValueError(f"invalid SSH port: {port}")
            command = [
                "ssh", "-i", str(key), "-p", str(port),
                "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"UserKnownHostsFile={run_dir / 'known_hosts'}",
                "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3", f"root@{address}",
            ]
            subprocess.run([*command, "true"], check=True, timeout=8)
            return command
        except (KeyError, ValueError, subprocess.SubprocessError) as error:
            last_error = str(error)
            time.sleep(4)
    raise RuntimeError(f"Pod {pod_id} did not become reachable: {last_error}")


def main():
    run_dir = Path(os.environ["BITZ_RUN_DIR"])
    archive = run_dir / "input.tar.gz"
    source = run_dir / "source.tar.gz"
    prebuilt = run_dir / "b300-linux-amd64.tar.gz"
    for bundle in (archive, source, prebuilt):
        if not bundle.is_file():
            raise FileNotFoundError(bundle)
    deadline = float(os.environ["BITZ_RENTAL_DEADLINE"])
    measurement_deadline = deadline - 120
    ssh = ssh_command(
        os.environ["BITZ_POD_ID"], run_dir,
        min(measurement_deadline, time.monotonic() + 480),
    )
    remote = "/root/bitz-bench"
    upload = f"mkdir -p {remote} && tar -xzf - -C {remote}"
    for bundle in (archive, source):
        with bundle.open("rb") as data:
            subprocess.run([*ssh, upload], stdin=data, check=True,
                           timeout=max(1, measurement_deadline - time.monotonic()))
    upload_binaries = f"mkdir -p {remote}/bin && tar -xzf - -C {remote}/bin"
    with prebuilt.open("rb") as data:
        subprocess.run([*ssh, upload_binaries], stdin=data, check=True,
                       timeout=max(1, measurement_deadline - time.monotonic()))
    budget = (measurement_deadline - time.monotonic() - 15) / 60
    if budget <= 0:
        raise RuntimeError("No measurement time remaining after upload")
    campaign = shlex.join([
        "python3", "campaign.py", "--arch", "sm_103", "--output", "results/b300",
        "--prebuilt", f"{remote}/bin",
        "--fixtures", "fixtures/b300", "--max-log", "32",
        "--shape", "21", "13", "--shape", "21", "14", "--budget-minutes", str(budget),
    ])
    action = f"""set -e
cd {remote}/world-bitz-cuda
mkdir -p results/b300
exec > >(tee results/setup.log) 2>&1
nvidia-smi
export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/nvidia/lib64:${{LD_LIBRARY_PATH:-}}"
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
if [ "${{driver%%.*}}" -lt 610 ]; then
    test -e /usr/local/cuda-13.3/compat/libcuda.so.1
    export LD_LIBRARY_PATH="/usr/local/cuda-13.3/compat:$LD_LIBRARY_PATH"
fi
exec {campaign}
"""
    try:
        result = subprocess.run(
            [*ssh, "bash -s"], input=action, text=True,
            timeout=max(1, measurement_deadline - time.monotonic()),
        )
    finally:
        # Keep the report and logs. The fixtures and profiler captures are large.
        collect = (
            f"tar -czf - --exclude='*.bin' --exclude='*.nsys-rep' "
            f"--exclude='*.sqlite' -C {remote}/world-bitz-cuda results"
        )
        partial = run_dir / "results.tar.gz.partial"
        with partial.open("wb") as data:
            subprocess.run([*ssh, collect], stdout=data, check=True,
                           timeout=max(1, deadline - time.monotonic() - 5))
        partial.rename(run_dir / "results.tar.gz")
        print(f"Results downloaded to {run_dir / 'results.tar.gz'}", flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
