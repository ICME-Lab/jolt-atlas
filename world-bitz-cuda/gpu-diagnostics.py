#!/usr/bin/env python3
"""Collect GKR baselines, controlled variants and profiles during one rental."""

import argparse
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import statistics
import struct
import time

from campaign import metadata, read_samples, run, safe_write, stats


CASES = (
    (13, 7, ("baseline", "tail-256")),
    (20, 12, ("baseline", "tail-256")),
    (25, 7, ("baseline",)),
    (21, 13, ("baseline",)),
    (21, 14, ("baseline",)),
)


def fixture_path(folder, t, s, opening_columns):
    suffix = "columns" if opening_columns else "p0"
    return folder / f"r{t}-c{s}-{suffix}.bin"


def validate_opening_fixture(path, t, s):
    with path.open("rb") as stream:
        header = stream.read(16)
    if len(header) != 16 or struct.unpack("<II", header[:8]) != (t, s) or header[12:] != b"COL1":
        raise ValueError(f"invalid columns fixture: {path}")
    minimum = 16 + 16 * (16 * 256 + (1 << t))
    if path.stat().st_size <= minimum:
        raise ValueError(f"truncated columns fixture: {path}")


def command(args, case, variant, reps, export=None):
    t, s = case
    tail = 256 if variant == "tail-256" else 1024
    env = {k: v for k, v in os.environ.items() if not k.startswith("BITZ_")}
    env.update(BITZ_SKIP_BATCH="1", BITZ_WARMUPS="1")
    env["BITZ_OPENING_COLUMNS" if args.opening_columns else "BITZ_PREPACK"] = "1"
    fixture = fixture_path(args.fixtures, t, s, args.opening_columns)
    has_fixture = fixture.is_file()
    if args.opening_columns and not has_fixture:
        raise FileNotFoundError(f"missing columns fixture: {fixture}")
    argv = [args.binary, t, s, reps, tail]
    if export is not None:
        argv.extend([fixture if has_fixture else "-", export])
    elif has_fixture:
        argv.append(fixture)
    return argv, env, has_fixture


def bounded_run(command_line, log, env, deadline, limit):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    return run(command_line, log, env, min(remaining, limit))


def digest(path):
    state = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            state.update(chunk)
    return state.hexdigest()


def sample(args, case, folder, variant, deadline):
    log = folder / f"{variant}.log"
    proof = folder / f"{variant}.bin"
    sums = proof.with_suffix(".bin.columns")
    argv, env, has_fixture = command(args, case, variant, 5, proof)
    if args.opening_columns:
        sums.unlink(missing_ok=True)
    status = bounded_run(argv, log, env, deadline, 150)
    if status is None:
        return {"status": "budget exhausted"}
    if status:
        proof.unlink(missing_ok=True)
        sums.unlink(missing_ok=True)
        return {"status": "failed", "log": log.name, "exit": status}
    samples = read_samples(log, "gpu_sample=")
    if len(samples) != 5:
        raise ValueError(f"expected five samples in {log}")
    m = read_samples(log, "row_log=")[-1]
    result = {
        "status": "ok", "input": "World" if has_fixture else "synthetic",
        "wall": stats([v["wall_ms"] for v in samples]),
        "device": stats([v["device_ms"] for v in samples]),
        "first_ms": sum(m[k] for k in ("first_ms", "plan_ms", "prepack_ms")),
        "resident_mib": m["resident_mib"], "proof_sha256": digest(proof),
    }
    if args.opening_columns:
        result["column_sums_sha256"] = digest(sums)
    if case != (13, 7) or variant != "baseline":
        proof.unlink()
        sums.unlink(missing_ok=True)
    return result


def stage(name):
    name = name.replace("message<(unsigned int)", "message<")
    for label, patterns in (
        ("integer column sums", ("column_tiles", "column_totals")),
        ("row exponentiation", ("column_row_images",)),
        ("column transcript", ("column_challenges",)),
        ("reset and transpose", ("reset(", "pack_tree")),
        ("lookup tables", ("make_tables", "make_products")),
        ("product tree", ("start_upper", "product_layer", "product_two_layers")),
        ("equality weights", ("eq_seed", "eq_extend")),
        ("compressed first rounds", ("compressed_message",)),
        ("packed folds and expansion", ("message<0", "message<1", "message<2")),
        ("dense rounds", ("message<3", "message<4")),
        ("partial reduction", ("reduce(",)),
        ("final reduction and transcript", ("finish_round",)),
        ("layer tails", ("layer_tail",)),
        ("output weights", ("eq_output_",)),
    ):
        if any(pattern in name for pattern in patterns):
            return label
    return "other"


def timeline(database, row_log):
    with sqlite3.connect(database) as db:
        rows = db.execute(
            "SELECT s.value, k.start, k.end, k.gridX, k.blockX "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.demangledName ORDER BY k.start"
        ).fetchall()
    if not rows:
        raise ValueError("profile contains no CUDA kernels")
    per_stage = defaultdict(float)
    layer = row_log - 1
    records = []
    end = rows[0][1]
    gap = 0
    for name, start, stop, grid, block in rows:
        phase = stage(name)
        duration = (stop - start) / 1e6
        per_stage[phase] += duration
        in_layer = phase in {
            "equality weights", "compressed first rounds", "packed folds and expansion",
            "dense rounds", "partial reduction", "final reduction and transcript", "layer tails",
        }
        records.append({"stage": phase, "layer": layer if in_layer else None,
                        "ms": duration, "grid_x": grid, "block_x": block, "kernel": name})
        if phase == "layer tails":
            layer -= 1
        gap += max(0, start - end)
        end = max(end, stop)
    return {"stages_ms": dict(per_stage), "gaps_ms": gap / 1e6, "launches": records}


def trace(args, case, folder, variant, deadline):
    argv, env, _ = command(args, case, variant, 1)
    prefix = folder / f"{variant}-trace"
    env["BITZ_PROFILE"] = "1"
    rc = bounded_run([
        "nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
        "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop", "-o", prefix, *argv,
    ], prefix.with_suffix(".log"), env, deadline, 75)
    sql = prefix.with_suffix(".sqlite")
    if rc == 0 and bounded_run([
        "nsys", "export", "--type=sqlite", "-o", sql, prefix.with_suffix(".nsys-rep"),
    ], prefix.with_suffix(".export.log"), env, deadline, 30) == 0:
        try:
            result = timeline(sql, case[0])
        except (ValueError, sqlite3.Error) as error:
            reason = str(error)
        else:
            result["diagnostics"] = read_samples(prefix.with_suffix(".log"), "gpu_diagnostics=")[-1]
            return {"status": "ok", **result}
    else:
        reason = "Nsight Systems did not produce a kernel trace"
    env.pop("BITZ_PROFILE")
    env["BITZ_TIMING"] = "1"
    log = folder / f"{variant}-timing-fallback.log"
    if bounded_run(argv, log, env, deadline, 30) == 0:
        return {"status": "internal timing only", "reason": reason,
                "diagnostics": read_samples(log, "gpu_diagnostics=")[-1]}
    return {"status": "failed", "reason": reason}


def counters(args, case, folder, deadline):
    if not shutil.which("ncu"):
        return {"status": "unavailable"}
    names = ["make_tables", "compressed_message<0", "message<4"] if case[1] == 7 else ["message<4"]
    argv, env, _ = command(args, case, "baseline", 1)
    env["BITZ_PROFILE"] = "1"
    result = {}
    for index, kernel in enumerate(names):
        log = folder / f"counters-{index}.csv"
        rc = bounded_run([
            "ncu", "--profile-from-start", "off", "--graph-profiling", "node",
            "--kernel-name-base", "demangled", "--kernel-name", f"regex:bitz_cuda::{kernel}",
            "--launch-count", "1", "--csv", "--page", "raw",
            "--section", "SpeedOfLight", "--section", "MemoryWorkloadAnalysis",
            "--section", "SchedulerStats", "--section", "WarpStateStats",
            "--section", "LaunchStats", *argv,
        ], log, env, deadline, 65)
        text = log.read_text(errors="replace") if log.exists() else ""
        if "ERR_NVGPUCTRPERM" in text:
            return {"status": "permission denied", "log": log.name}
        result[kernel] = {"exit": rc, "log": log.name, "captured": "Kernel Name" in text and ("dram__" in text or "sm__" in text)}
    return result


def report(output, data):
    safe_write(output / "diagnostics.json", data)
    scope = "column fold and GKR" if data.get("opening_columns") else "GKR"
    lines = [f"# B300 {scope} diagnostics", "", f"- GPU: {data['gpu']}", ""]
    if "device_copy_gb_s" in data:
        lines += [f"- Device copy reference: {data['device_copy_gb_s']:.0f} GB/s of reads plus writes.", ""]
    for name, case in data["cases"].items():
        lines += [f"## {name}", ""]
        baseline = case["variants"].get("baseline", {})
        for variant, result in case["variants"].items():
            if result["status"] != "ok":
                lines.append(f"- {variant}: {result['status']}")
                continue
            wall = result["wall"]["median_ms"]
            text = (f"{wall:.3f} ms median, {result['first_ms']:.3f} ms first, "
                    f"{result['resident_mib']:.0f} MiB resident, {result['input']} input")
            if variant != "baseline" and baseline.get("status") == "ok":
                delta = baseline["wall"]["median_ms"] - wall
                same = (baseline["proof_sha256"] == result["proof_sha256"] and
                    baseline.get("column_sums_sha256") == result.get("column_sums_sha256"))
                text += f", {delta:+.3f} ms saved, {'matching' if same else 'MISMATCH'} proof"
            lines.append(f"- {variant}: {text}.")
        for variant, trace_result in case.get("traces", {}).items():
            lines.append(f"- {variant} trace: {trace_result['status']}.")
            if trace_result["status"] == "ok":
                for phase, elapsed in sorted(trace_result["stages_ms"].items(), key=lambda item: -item[1]):
                    lines.append(f"  - {phase}: {elapsed:.3f} ms.")
                lines.append(f"  - Between kernel nodes: {trace_result['gaps_ms']:.3f} ms.")
        lines.append("")
    for slow, reference in (("r25-c7", "r20-c12"), ("r21-c14", "r21-c13")):
        traces = [data["cases"].get(name, {}).get("traces", {}).get("baseline", {})
                  for name in (slow, reference)]
        if all(t.get("status") == "ok" for t in traces):
            a, b = (t["stages_ms"] for t in traces)
            delta = {key: a.get(key, 0) - b.get(key, 0) for key in a.keys() | b.keys()}
            delta["between kernel nodes"] = traces[0]["gaps_ms"] - traces[1]["gaps_ms"]
            lines.extend([f"## Baseline trace difference, {slow} minus {reference}", ""])
            for phase, elapsed in sorted(delta.items(), key=lambda item: -abs(item[1])):
                lines.append(f"- {phase}: {elapsed:+.3f} ms.")
            lines.append("")
    (output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--budget-minutes", type=float, required=True)
    parser.add_argument("--opening-columns", action="store_true",
                        help="include the column fold and require a columns fixture for every shape")
    args = parser.parse_args()
    if not math.isfinite(args.budget_minutes) or args.budget_minutes <= 0:
        parser.error("budget must be positive")
    args.output = args.output.resolve()
    args.binary = args.binary.resolve()
    args.fixtures = args.fixtures.resolve()
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        parser.error(f"missing CUDA executable: {args.binary}")
    if args.opening_columns:
        for t, s, _ in CASES:
            try:
                validate_opening_fixture(fixture_path(args.fixtures, t, s, True), t, s)
            except (OSError, ValueError) as error:
                parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.budget_minutes * 60
    data = {"gpu": metadata(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                             "--format=csv,noheader"]), "cases": {}, "opening_columns": args.opening_columns,
            "nsys": metadata(["nsys", "--version"]), "ncu": metadata(["ncu", "--version"])}
    copy_log = args.output / "device-copy.log"
    if bounded_run([args.binary, "--bandwidth"], copy_log, os.environ, deadline, 25) == 0:
        copy_samples = read_samples(copy_log, "hbm_copy_sample=")
        data["device_copy_gb_s"] = statistics.median(v["read_write_gb_s"] for v in copy_samples)
    for t, s, variants in CASES:
        if time.monotonic() >= deadline:
            break
        name = f"r{t}-c{s}"
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        case = {"variants": {}}
        data["cases"][name] = case
        for variant in variants:
            entry = sample(args, (t, s), folder, variant, deadline)
            case["variants"][variant] = entry
            report(args.output, data)
            print(f"{name} {variant}: {entry['status']}", flush=True)
            baseline = case["variants"]["baseline"]
            if (entry["status"] == baseline["status"] == "ok" and
                    (entry["proof_sha256"] != baseline["proof_sha256"] or
                     entry.get("column_sums_sha256") != baseline.get("column_sums_sha256"))):
                raise SystemExit(f"{name} {variant}: proof or column sums differ from baseline")
        traces = case["traces"] = {}
        if case["variants"]["baseline"]["status"] == "ok" and time.monotonic() < deadline:
            traces["baseline"] = trace(args, (t, s), folder, "baseline", deadline)
            report(args.output, data)
    # Counters can require privileged access and replay. Keep these probes
    # after the proofs and timelines have been written.
    for shape in ((25, 7), (20, 12)):
        name = f"r{shape[0]}-c{shape[1]}"
        case = data["cases"].get(name)
        if case and case["variants"]["baseline"]["status"] == "ok" and time.monotonic() < deadline:
            case["counters"] = counters(args, shape, args.output / name, deadline)
            report(args.output, data)
            if case["counters"].get("status") == "permission denied":
                break
    if len(data["cases"]) != len(CASES) or any(
        data["cases"][f"r{t}-c{s}"]["variants"].get("baseline", {}).get("status") != "ok"
        for t, s, _ in CASES
    ):
        raise SystemExit("The diagnostic sweep is incomplete; see diagnostics.json")


if __name__ == "__main__":
    main()
