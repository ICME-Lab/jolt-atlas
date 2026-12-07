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


POST_CHECK_SHAPES = {(13, 7), (8, 12)}
RING_CHECK_SHAPES = {(13, 7), (16, 7), (7, 14)}
POST_CASES = (
    (13, 7, ("baseline", "post")),
    (8, 12, ("baseline", "post")),
    (20, 12, ("baseline", "post")),
    (25, 7, ("baseline", "post")),
    (21, 13, ("baseline", "post")),
    (21, 14, ("baseline", "post")),
)

RING_CASES = tuple((t, s, ("baseline", "prefix"))
                   for t, s in ((13, 7), (16, 7), (7, 14), (20, 12), (25, 7), (14, 21), (21, 14)))


GKR_VARIANTS = ("baseline", "fold-tables", "shared-xor", "dense-tiles", "combined")
GKR_VARIANT_CASES = tuple((t, s, GKR_VARIANTS) for t, s in ((13, 7), (7, 14), (14, 21), (21, 14)))


def validation_shapes(args):
    if args.gkr_variants:
        return {(13, 7), (7, 14)}
    return RING_CHECK_SHAPES if args.ring_switch else POST_CHECK_SHAPES


def fixture_path(folder, t, s, opening_columns):
    suffix = "columns" if opening_columns else "p0"
    return folder / f"r{t}-c{s}-{suffix}.bin"


def validate_opening_fixture(path, t, s):
    with path.open("rb") as stream:
        header = stream.read(16)
    if len(header) != 16:
        raise ValueError(f"truncated columns fixture: {path}")
    row_log, col_log, pattern, tag = struct.unpack("<III4s", header)
    if (row_log, col_log) != (t, s) or pattern > 4 or tag not in (b"COL2", b"CLS2"):
        raise ValueError(f"invalid columns fixture (regenerate for bitz/v2): {path}")
    minimum = 16 + 16 * (16 * 256 + ((1 << t) if tag == b"COL2" else 0))
    if path.stat().st_size <= minimum:
        raise ValueError(f"truncated columns fixture: {path}")


def statement_path(folder, t, s):
    return folder / f"r{t}-c{s}-post.bin"


def reference_path(folder, t, s):
    return folder / f"r{t}-c{s}-post-reference.bin"


def ring_path(folder, t, s, reference=False):
    suffix = "-reference" if reference else ""
    return folder / f"r{t}-c{s}-ring{suffix}.bin"


def command(args, case, variant, reps, export=None):
    t, s = case
    phase = "prefix" if args.gkr_variants else variant
    tail = 256 if variant == "tail-256" else 1024
    env = {k: v for k, v in os.environ.items() if not k.startswith("BITZ_")}
    env.update(BITZ_SKIP_BATCH="1", BITZ_WARMUPS="1")
    env["BITZ_OPENING_COLUMNS" if args.opening_columns else "BITZ_PREPACK"] = "1"
    fixture = fixture_path(args.fixtures, t, s, args.opening_columns)
    has_fixture = fixture.is_file()
    if args.opening_columns and not has_fixture:
        raise FileNotFoundError(f"missing columns fixture: {fixture}")
    if phase in ("post", "prefix"):
        env["BITZ_POST_STATEMENT"] = str(statement_path(args.fixtures, t, s))
    if phase == "prefix":
        env["BITZ_RING_STATEMENT"] = str(ring_path(args.fixtures, t, s))
    binary = args.binary.with_name(f"{args.binary.name}-{variant}") if args.gkr_variants else args.binary
    argv = [binary, t, s, reps, tail]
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
    post_proof = proof.with_suffix(".bin.post")
    ring_proof = proof.with_suffix(".bin.ring")
    keep = case in (validation_shapes(args) if args.post_gkr else {(13, 7)})
    phase = "prefix" if args.gkr_variants else variant
    export = args.gkr_variants or not args.post_gkr or keep
    argv, env, has_fixture = command(args, case, variant, 5, proof if export else None)
    if args.gkr_variants and not keep:
        env["BITZ_SKIP_RING_BASIS_EXPORT"] = "1"
    if args.opening_columns:
        sums.unlink(missing_ok=True)
    if args.post_gkr:
        post_proof.unlink(missing_ok=True)
        ring_proof.unlink(missing_ok=True)
        proof.unlink(missing_ok=True)
    status = bounded_run(argv, log, env, deadline, 150)
    if status is None:
        return {"status": "budget exhausted"}
    if status:
        proof.unlink(missing_ok=True)
        sums.unlink(missing_ok=True)
        post_proof.unlink(missing_ok=True)
        ring_proof.unlink(missing_ok=True)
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
        "resident_mib": m["resident_mib"],
        "target": re.search(r"\btarget=([0-9a-f]{32})", log.read_text()).group(1),
    }
    if export:
        result["proof_sha256"] = digest(proof)
        if args.opening_columns:
            result["column_sums_sha256"] = digest(sums)
    if phase in ("post", "prefix"):
        value = re.search(r"\bpost_valid=1 post_evaluation=([0-9a-f]{32})", log.read_text())
        if not value:
            raise ValueError(f"missing device post-GKR claim check in {log}")
        result["post_evaluation"] = value.group(1)
        if export:
            result["post_sha256"] = digest(post_proof)
            if keep:
                expected = digest(reference_path(args.fixtures, *case))
                result["post_reference_match"] = result["post_sha256"] == expected
                if not result["post_reference_match"]:
                    result["status"] = "mismatch against World post-GKR"
    if phase == "prefix":
        records = log.read_text()
        if "ring_basis_valid=1" not in records.splitlines():
            raise ValueError(f"missing packed witness and ring basis check in {log}")
        value = re.search(r"\bring_valid=1 packed_target=([0-9a-f]{32})", records)
        if not value:
            raise ValueError(f"missing device ring-switch claim check in {log}")
        result["ring_basis_match"] = True
        result["packed_target"] = value.group(1)
        if export:
            result["ring_sha256"] = digest(ring_proof)
            if keep:
                expected = digest(ring_path(args.fixtures, *case, reference=True))
                result["ring_reference_match"] = result["ring_sha256"] == expected
                if not result["ring_reference_match"]:
                    result["status"] = "mismatch against World ring switch"
    if args.gkr_variants and not keep:
        for path in (proof, sums, post_proof, ring_proof):
            path.unlink()
    if not args.post_gkr and (not keep or variant != "baseline"):
        proof.unlink()
        sums.unlink(missing_ok=True)
    return result


def same_prefix(first, second, compare_full=False):
    keys = ("target", "proof_sha256", "column_sums_sha256")
    if compare_full:
        keys += ("post_sha256", "ring_sha256", "post_evaluation", "packed_target")
    return all(first.get(key) == second.get(key) for key in keys)


def stage(name):
    name = name.replace("message<(unsigned int)", "message<")
    for label, patterns in (
        ("post statement digest", ("post_blake_",)),
        ("post row projection", ("post_projection_tables", "project_rows", "sum_projected_rows")),
        ("post row and column sumchecks", ("post_axis_",)),
        ("packed column contraction or ring scan", ("ring_contract_bits", "ring_direct_columns")),
        ("post column weights", ("ring_join_",)),
        ("ring claims", ("ring_reduce_retained", "ring_claim_reduce")),
        ("ring transcript", ("ring_bind",)),
        ("ring packed basis and target", ("ring_fill_basis", "ring_scale_ood", "ring_byte_tables", "ring_target")),
        ("post reduction and transcript", ("post_finish",)),
        ("post tail", ("post_tail",)),
        ("post timestamps", ("post_start_timing",)),
        ("integer column sums", ("column_tiles", "column_totals")),
        ("row exponentiation", ("column_row_images",)),
        ("column transcript", ("column_challenges", "column_blake_")),
        ("reset and transpose", ("reset(", "pack_tree")),
        ("lookup tables", ("make_tables", "make_products")),
        ("product tree", ("start_upper", "product_layer", "product_two_layers")),
        ("equality weights", ("eq_seed", "eq_extend")),
        ("compressed first rounds", ("compressed_message",)),
        ("packed folds and expansion", ("message<0", "message<1", "message<2", "make_fold_tables")),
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


def post_timing(log, case):
    summaries = read_samples(log, "post_timing=")
    rounds = read_samples(log, "post_round=")
    if not summaries or len(rounds) != sum(case):
        return {}
    summary = summaries[-1]
    if any(round["post_round"] != index for index, round in enumerate(rounds, 1)):
        raise ValueError(f"post-GKR timing omitted a round in {log}")
    column_hash = {}
    if any(line.startswith("column_timing=") for line in log.read_text().splitlines()):
        column_hash = read_samples(log, "column_timing=")[-1]
    return {
        "rounds": rounds, "digest_ready_ms": summary["digest_ready_ms"],
        "projection_ms": summary["projection_ms"],
        "row_rounds_ms": summary["row_rounds_ms"],
        "column_contraction_ms": summary["column_contraction_ms"],
        "column_rounds_ms": summary["column_rounds_ms"],
        "ring_ms": summary["ring_ms"],
        "elapsed_ms": summary["elapsed_ms"],
        "column_hash": column_hash,
    }


def trace(args, case, folder, variant, deadline):
    argv, env, _ = command(args, case, variant, 1)
    include_post = args.gkr_variants or variant in ("post", "prefix")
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
            if include_post:
                result["post_timing"] = post_timing(prefix.with_suffix(".log"), case)
            return {"status": "ok", **result}
    else:
        reason = "Nsight Systems did not export a kernel timeline"
    if rc == 0 and prefix.with_suffix(".qdstrm").is_file():
        log = prefix.with_suffix(".log")
        result = {"status": "raw trace saved", "reason": reason,
                  "diagnostics": read_samples(log, "gpu_diagnostics=")[-1]}
        if include_post:
            result["post_timing"] = post_timing(log, case)
        if not include_post or result["post_timing"]:
            return result
    env.pop("BITZ_PROFILE")
    env["BITZ_TIMING"] = "1"
    log = folder / f"{variant}-timing-fallback.log"
    if bounded_run(argv, log, env, deadline, 30) == 0:
        result = {"status": "internal timing only", "reason": reason,
                  "diagnostics": read_samples(log, "gpu_diagnostics=")[-1]}
        if include_post:
            result["post_timing"] = post_timing(log, case)
        return result
    return {"status": "failed", "reason": reason}


def counters(args, case, folder, deadline, gkr_variant=None):
    if not shutil.which("ncu"):
        return {"status": "unavailable"}
    names = ["make_tables", "compressed_message<0", "message<4"] if case[1] == 7 else ["message<4"]
    if args.post_gkr:
        names = ["project_rows", "ring_contract_bits", "ring_fill_basis"] if args.ring_switch else [
            "project_rows", "ring_direct_columns", "post_axis_fold"]
    variant = "prefix" if args.ring_switch else "post" if args.post_gkr else "baseline"
    if gkr_variant:
        variant = gkr_variant
        names = ["compressed_message<\\(unsigned int\\)1", "message<\\(unsigned int\\)4"]
    argv, env, _ = command(args, case, variant, 1)
    env["BITZ_PROFILE"] = "1"
    result = {}
    for index, kernel in enumerate(names):
        log = folder / f"{variant}-counters-{index}.csv"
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
    scope = ("column fold through Flock handoff" if data.get("ring_switch") else
             "column fold through post-GKR" if data.get("post_gkr") else
             "column fold and GKR" if data.get("opening_columns") else "GKR")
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
            if result.get("prefix_match"):
                delta = baseline["wall"]["median_ms"] - wall
                if data.get("gkr_variants") or variant in ("post", "prefix"):
                    extra_vram = result["resident_mib"] - baseline["resident_mib"]
                    check = "opening records" if data.get("gkr_variants") else (
                        "proof and column records" if "proof_sha256" in result else "GKR target")
                    text += f", {-delta:+.3f} ms and {extra_vram:+.0f} MiB, matching {check}"
                else:
                    text += f", {delta:+.3f} ms saved, matching proof"
            if result.get("post_reference_match"):
                text += ", matching World post-GKR reference"
            if result.get("ring_reference_match"):
                text += ", matching World and Flock ring reference"
            lines.append(f"- {variant}: {text}.")
        for variant, trace_result in case.get("traces", {}).items():
            lines.append(f"- {variant} trace: {trace_result['status']}.")
            stages = trace_result.get("post_timing")
            if stages and "projection_ms" in stages:
                lines.append(f"  - Post-GKR {stages['elapsed_ms']:.3f} ms, including row projection "
                             f"{stages['projection_ms']:.3f}, row rounds {stages['row_rounds_ms']:.3f}, "
                             f"column contraction {stages['column_contraction_ms']:.3f}, "
                             f"column rounds {stages['column_rounds_ms']:.3f}.")
                if data.get("ring_switch"):
                    lines.append(f"  - Ring switch and basis {stages['ring_ms']:.3f} ms.")
                lines.append(f"  - Overlapped digest ready at {stages['digest_ready_ms']:.3f} ms.")
                if stage_hash := stages.get("column_hash"):
                    lines.append(f"  - Column binding {stage_hash['hash_ms']:.3f} ms, "
                                 f"tree waiting for it {stage_hash['wait_ms']:.3f} ms.")
            if trace_result["status"] == "ok":
                for phase, elapsed in sorted(trace_result["stages_ms"].items(), key=lambda item: -item[1]):
                    lines.append(f"  - {phase}: {elapsed:.3f} ms.")
                lines.append(f"  - Between kernel nodes: {trace_result['gaps_ms']:.3f} ms.")
        lines.append("")
    for slow, reference in (("r25-c7", "r20-c12"), ("r21-c14", "r21-c13")):
        key = "prefix" if data.get("ring_switch") else "post" if data.get("post_gkr") else "baseline"
        traces = [data["cases"].get(name, {}).get("traces", {}).get(key, {})
                  for name in (slow, reference)]
        if all(t.get("status") == "ok" for t in traces):
            a, b = (t["stages_ms"] for t in traces)
            delta = {key: a.get(key, 0) - b.get(key, 0) for key in a.keys() | b.keys()}
            delta["between kernel nodes"] = traces[0]["gaps_ms"] - traces[1]["gaps_ms"]
            lines.extend([f"## {key} trace difference, {slow} minus {reference}", ""])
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
    parser.add_argument("--post-gkr", action="store_true",
                        help="measure matched column/GKR and post-GKR runs with World fixtures")
    parser.add_argument("--ring-switch", action="store_true",
                        help="measure the World opening prefix through the Flock handoff")
    parser.add_argument("--gkr-variants", action="store_true",
                        help="compare five GKR binaries on the complete opening prefix")
    args = parser.parse_args()
    args.ring_switch |= args.gkr_variants
    args.post_gkr |= args.ring_switch
    args.opening_columns |= args.post_gkr
    cases = (GKR_VARIANT_CASES if args.gkr_variants else RING_CASES if args.ring_switch
             else POST_CASES if args.post_gkr else CASES)
    if not math.isfinite(args.budget_minutes) or args.budget_minutes <= 0:
        parser.error("budget must be positive")
    args.output = args.output.resolve()
    args.binary = args.binary.resolve()
    args.fixtures = args.fixtures.resolve()
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        parser.error(f"missing CUDA executable: {args.binary}")
    if args.gkr_variants:
        for variant in GKR_VARIANTS:
            binary = args.binary.with_name(f"{args.binary.name}-{variant}")
            if not binary.is_file() or not os.access(binary, os.X_OK):
                parser.error(f"missing CUDA executable: {binary}")
    if args.opening_columns:
        for t, s, _ in cases:
            try:
                validate_opening_fixture(fixture_path(args.fixtures, t, s, True), t, s)
                if args.post_gkr:
                    statement = statement_path(args.fixtures, t, s)
                    if not statement.is_file() or not statement.stat().st_size:
                        raise ValueError(f"missing post-GKR statement: {statement}")
                    if (t, s) in validation_shapes(args):
                        reference = reference_path(args.fixtures, t, s)
                        if reference.stat().st_size != 16 * (3 * (t + s) + 2):
                            raise ValueError(f"invalid World post-GKR reference: {reference}")
                    if args.ring_switch:
                        ring = ring_path(args.fixtures, t, s)
                        with ring.open("rb") as stream:
                            header = stream.read(12)
                        if len(header) != 12:
                            raise ValueError(f"truncated ring fixture: {ring}")
                        magic, size, ood = struct.unpack("<4sII", header)
                        if (magic != b"RNG1" or not size or ood not in (0, t+s-7) or
                                ring.stat().st_size != 12 + size + (16*(ood+1) if ood else 0)):
                            raise ValueError(f"invalid ring fixture: {ring}")
                        if (t, s) in validation_shapes(args):
                            reference = ring_path(args.fixtures, t, s, reference=True)
                            if reference.stat().st_size != 16 * (138 + (1 << (t + s - 7))):
                                raise ValueError(f"invalid World ring reference: {reference}")
            except (OSError, ValueError) as error:
                parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.budget_minutes * 60
    data = {"gpu": metadata(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                             "--format=csv,noheader"]), "cases": {}, "opening_columns": args.opening_columns,
            "post_gkr": args.post_gkr, "ring_switch": args.ring_switch, "gkr_variants": args.gkr_variants, "nsys": metadata(["nsys", "--version"]), "ncu": metadata(["ncu", "--version"])}
    copy_log = args.output / "device-copy.log"
    if bounded_run([args.binary, "--bandwidth"], copy_log, os.environ, deadline, 25) == 0:
        copy_samples = read_samples(copy_log, "hbm_copy_sample=")
        data["device_copy_gb_s"] = statistics.median(v["read_write_gb_s"] for v in copy_samples)
    for t, s, variants in cases:
        if time.monotonic() >= deadline:
            break
        name = f"r{t}-c{s}"
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        case = {"variants": {}}
        data["cases"][name] = case
        for variant in variants:
            entry = sample(args, (t, s), folder, variant, deadline)
            baseline = case["variants"].get("baseline")
            if baseline and entry["status"] == baseline["status"] == "ok":
                entry["prefix_match"] = same_prefix(entry, baseline, args.gkr_variants)
                if not entry["prefix_match"]:
                    entry["status"] = "mismatch against baseline proof or opening records"
            case["variants"][variant] = entry
            report(args.output, data)
            print(f"{name} {variant}: {entry['status']}", flush=True)
            if entry.get("prefix_match") is False:
                raise SystemExit(f"{name} {variant}: {entry['status']}; see {folder}")
            if args.post_gkr and (t, s) in validation_shapes(args) and entry["status"] != "ok":
                raise SystemExit(f"{name} {variant}: small validation failed; see {folder}")
    trace_variant = "prefix" if args.ring_switch else "post" if args.post_gkr else "baseline"
    trace_cases = sorted(cases, key=lambda shape: -(shape[0]+shape[1])) if args.post_gkr else cases
    for t, s, variants in trace_cases:
        if args.gkr_variants and (t, s) in validation_shapes(args):
            continue
        name = f"r{t}-c{s}"
        case = data["cases"].get(name)
        for variant in (variants if args.gkr_variants else (trace_variant,)):
            if case and case["variants"].get(variant, {}).get("status") == "ok" and time.monotonic() < deadline:
                case.setdefault("traces", {})[variant] = trace(
                    args, (t, s), args.output / name, variant, deadline)
                report(args.output, data)
    # Counters can require privileged access and replay. Keep these probes
    # after the proofs and timelines have been written.
    counter_shapes = ((14, 21),) if args.ring_switch else ((21, 13),) if args.post_gkr else ((25, 7), (20, 12))
    for shape in counter_shapes:
        name = f"r{shape[0]}-c{shape[1]}"
        case = data["cases"].get(name)
        if case and case["variants"]["baseline"]["status"] == "ok" and time.monotonic() < deadline:
            if args.gkr_variants:
                case["counters"] = {}
                for variant in ("baseline", "combined"):
                    counters_result = counters(args, shape, args.output / name, deadline, variant)
                    case["counters"][variant] = counters_result
                    report(args.output, data)
                    if counters_result.get("status") == "permission denied":
                        break
            else:
                case["counters"] = counters(args, shape, args.output / name, deadline)
                report(args.output, data)
    if len(data["cases"]) != len(cases) or any(
        data["cases"][f"r{t}-c{s}"]["variants"].get(mode, {}).get("status") != "ok"
        for t, s, variants in cases for mode in (variants if args.post_gkr else ("baseline",))
    ):
        raise SystemExit("The diagnostic sweep is incomplete; see diagnostics.json")


if __name__ == "__main__":
    main()
