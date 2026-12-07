#!/usr/bin/env python3
"""Measure CUDA GKR on its own, with World fixtures where available."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import time

from campaign import SETTINGS, decision, metadata, read_samples, run, safe_write, shape, stats


def measure(args, case, binary, fixture, name, deadline, timing=False):
    tail, ahead, prepack = SETTINGS[name]
    tag = f"{name}-timing" if timing else name
    log = case / f"{tag}.log"
    proof = case / f"{tag}.bin"
    t, s = (int(value[1:]) for value in case.name.split("-"))
    env = dict(os.environ)
    for flag in ("BITZ_PREPACK", "BITZ_TIMING", "BITZ_PROFILE", "BITZ_CHECK_API",
                 "BITZ_ZERO_POINT", "BITZ_SKIP_BATCH", "BITZ_REQUIRE_LOOKAHEAD"):
        env.pop(flag, None)
    env["BITZ_WARMUPS"] = "1"
    if prepack:
        env["BITZ_PREPACK"] = "1"
    if timing:
        env["BITZ_TIMING"] = "1"
        env["BITZ_SKIP_BATCH"] = "1"
    command = [binary, t, s, 1 if timing else args.reps, tail, ahead]
    if fixture.is_file():
        command += [fixture, proof]
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return {"status": "budget exhausted"}
    result = run(command, log, env, min(remaining, 180))
    if result:
        output = log.read_text()
        reason = "GPU memory" if "out of memory" in output.lower() else "execution"
        return {"status": "failed", "reason": reason, "log": log.name}
    metrics = read_samples(log, "row_log=")[-1]
    samples = read_samples(log, "gpu_sample=")
    target = re.search(r"\btarget=([0-9a-f]{32})", log.read_text())
    if target is None:
        raise ValueError(f"missing GKR target in {log}")
    entry = {
        "status": "ok", "metrics": metrics, "samples": samples, "target": target[1],
        "wall": stats([sample["wall_ms"] for sample in samples]),
        "device": stats([sample["device_ms"] for sample in samples]),
        "first_ms": sum(metrics[key] for key in ("first_ms", "plan_ms", "prepack_ms")),
    }
    if timing:
        entry["diagnostics"] = read_samples(log, "gpu_diagnostics=")[-1]
    else:
        entry["batch"] = read_samples(log, "gpu_batch=")[-1]
    if proof.is_file():
        entry["proof_sha256"] = hashlib.sha256(proof.read_bytes()).hexdigest()
        if case.name != "r12-c8" or name != "single" or timing:
            proof.unlink()
    return entry


def write_report(output, data):
    lines = [
        "# World BitZ GKR on B300", "",
        "Measurements cover resident GKR through the factored claim. Inputs marked synthetic use",
        "the benchmark's deterministic GPU-generated row images and transcript prefix.",
        "World inputs use a prefix prepared outside the GPU Pod. Variant agreement is checked",
        "by the exported proof hash when available and by the final target for synthetic inputs.",
        "", f"- GPU: {data['gpu']}", "",
    ]
    for name, case in data["cases"].items():
        lines.append(f"- {name}, {case['input']}")
        for variant, entry in case["variants"].items():
            if entry["status"] != "ok":
                reason = entry.get("reason", entry["status"])
                lines.append(f"  - {variant}: {reason}.")
                continue
            if "diagnostics" in entry:
                stages = entry["diagnostics"]
                lines.append(f"  - Timing with instrumentation: SHAKE {stages['shake_ms']:.3f} ms, "
                             f"round reductions {stages['finish_reduce_ms']:.3f} ms, "
                             f"tail arithmetic {stages['tail_arithmetic_ms']:.3f} ms.")
                continue
            m = entry["metrics"]
            batch = entry["batch"]["batch_wall_ms"]
            wall = entry["wall"]["median_ms"]
            lines.append(f"  - {variant}: median {wall:.3f} ms, first {entry['first_ms']:.3f} ms "
                         f"including plan and any prepack, batch {batch:.3f} ms per proof, "
                         f"resident {m['resident_mib']:.0f} MiB, "
                         f"lookahead steps {m['lookahead_steps']:.0f}.")
        if "lookahead" in case:
            lines.append(f"  - Lookahead comparison: {case['lookahead']}.")
        if "agreement" in case:
            lines.append(f"  - Successful variants: {case['agreement']}.")
    (output / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--budget-minutes", type=float, required=True)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    deadline = time.monotonic() + args.budget_minutes * 60
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    binary = args.binary.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"missing CUDA executable: {binary}")
    data = {
        "gpu": metadata(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                         "--format=csv,noheader"]),
        "cases": {},
    }
    dimensions = [shape(total, layout) for total in range(20, 33, 2)
                  for layout in ("balanced", "few-columns", "many-columns")]
    dimensions += [(21, 13), (21, 14)]
    for t, s in dimensions:
        case_name = f"r{t}-c{s}"
        case = output / case_name
        case.mkdir(exist_ok=True)
        fixture = args.fixtures.resolve() / f"{case_name}-p0.bin"
        variants = {}
        result = {"input": "World" if fixture.is_file() else "synthetic", "variants": variants}
        data["cases"][case_name] = result
        names = ("single", "ahead", "raw") if t + s >= 30 or (t, s) == (12, 8) else ("single", "ahead")
        for name in names:
            variants[name] = measure(args, case, binary, fixture, name, deadline)
            safe_write(output / "campaign.json", data)
            entry = variants[name]
            print(f"{case_name} {name}: {entry['status']}", flush=True)
        successful = [entry for entry in variants.values() if entry["status"] == "ok"]
        if len(successful) > 1:
            agreement = {entry.get("proof_sha256", entry["target"]) for entry in successful}
            result["agreement"] = "matching" if len(agreement) == 1 else "MISMATCH"
            if len(agreement) > 1:
                safe_write(output / "campaign.json", data)
                write_report(output, data)
                raise SystemExit(f"{case_name}: GKR output differs between variants")
        single, ahead = variants["single"], variants["ahead"]
        if single["status"] == ahead["status"] == "ok":
            result["lookahead"] = (
                decision(single["wall"], ahead["wall"], 0.03)
                if ahead["metrics"]["lookahead_steps"] else "inactive"
            )
        if (t, s) in {(20, 12), (21, 13)} and single["status"] == "ok":
            variants["single-timing"] = measure(args, case, binary, fixture, "single", deadline, timing=True)
        safe_write(output / "campaign.json", data)
        write_report(output, data)
        if time.monotonic() >= deadline:
            break


if __name__ == "__main__":
    main()
