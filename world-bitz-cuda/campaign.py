#!/usr/bin/env python3
"""Run one resumable World BitZ GKR CPU/CUDA benchmark campaign."""
import argparse
import filecmp
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import sqlite3
import statistics
import time
import subprocess

ROOT = Path(__file__).resolve().parent
SETTINGS = {
    "single": (1024, 0, True),
    "ahead": (1024, 8192, True),
    "raw": (1024, 0, False),
    "short-tail": (64, 0, True),
    "mid-tail": (256, 0, True),
    "early-ahead": (256, 4096, True),
    "late-ahead": (1024, 32768, True),
}


def shape(total, layout):
    row = {"few-columns": total - 7, "balanced": (3 * total + 4) // 5,
           "many-columns": 7}[layout]
    row = min(28, max(7, min(row, total - 7)))
    return row, total - row


def fields(line):
    return {key: float(value) for key, value in
            re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)(?=\s|$)", line)}


def read_samples(path, prefix):
    result = [fields(line) for line in path.read_text().splitlines() if line.startswith(prefix)]
    if not result:
        raise ValueError(f"no {prefix} in {path}")
    return result


def stats(values):
    median = statistics.median(values)
    return {"median_ms": median, "mad_ms": statistics.median(abs(v - median) for v in values)}


def decision(reference, candidate, margin):
    """Treat noisy or practically small gains as unresolved."""
    delta = reference["median_ms"] - candidate["median_ms"]
    error = max(reference["median_ms"] * margin, reference["mad_ms"] + candidate["mad_ms"])
    return "faster" if delta > error else "slower" if delta < -error else "unresolved"


def safe_write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def run(command, log, env=None, timeout=None):
    with log.open("w") as out:
        try:
            process = subprocess.Popen([str(arg) for arg in command], cwd=ROOT, env=env,
                                       stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            out.write(f"\n{exc}\n")
            return -1
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            out.write(f"\n{exc}\n")
            return -1


def metadata(command):
    try:
        return subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.STDOUT,
                                       timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def read_optional(path):
    try:
        return Path(path).read_text()
    except OSError:
        return None


def fingerprint():
    paths = [path for path in ROOT.glob("*") if path.suffix in {".cu", ".cuh", ".py"}
             or path.name == "Makefile"]
    paths += list((ROOT / "vendor").rglob("*.cuh"))
    paths += [ROOT / "oracle/src/main.rs", ROOT / "oracle/Cargo.toml"]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def kernel_breakdown(path):
    groups = {
        "pack/tree": ("pack_tree", "make_tables", "make_products", "start_upper", "product_layer",
                      "product_two_layers"),
        "equality weights": ("eq_seed", "eq_extend"),
        "compressed rounds": ("compressed_message",),
        "dense rounds": ("message<",),
        "lookahead": ("lookahead<",),
        "reduction / SHAKE": ("finish_round", "finish_lookahead", "reduce_lookahead", "reduce("),
        "tail": ("layer_tail",),
        "handoff weights": ("eq_output_",),
    }
    with sqlite3.connect(path) as db:
        records = db.execute(
            'SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k '
            'JOIN StringIds s ON s.id = k.demangledName ORDER BY k.start'
        ).fetchall()
    if not records:
        raise ValueError("no CUDA kernel samples in profiler capture")
    totals = {}
    kernels = {}
    idle = 0
    end = records[0][1]
    for name, start, stop in records:
        stage = next((label for label, needles in groups.items()
                     if any(needle in name for needle in needles)), "other")
        duration = (stop - start) / 1e6
        totals[stage] = totals.get(stage, 0) + duration
        entry = kernels.setdefault(name, {"calls": 0, "ms": 0})
        entry["calls"] += 1
        entry["ms"] += duration
        idle += max(0, start - end)
        end = max(end, stop)
    totals["between kernel nodes"] = idle / 1e6
    return {"groups_ms": totals, "kernels": kernels}


class BudgetExhausted(RuntimeError):
    pass


def build_oracle(rust, log, env=None, timeout=None):
    return run(["cargo", f"+{rust}", "build", "--release", "--manifest-path", "oracle/Cargo.toml",
                "--target-dir", "oracle/target"], log, env, timeout)


def expected_gpu_bytes(t, s):
    # Buffers common to raw and prepacked single-round plans, excluding
    # CUDA context, allocation alignment, transcript and optional diagnostics.
    count, rows, columns = 2**(t + s), 2**t, 2**s
    top, split = t + s - 2, min(s, 12)
    parts = max(2**(top - split), 2**(top - 1 - min(split, 8)))
    scratch = 2 * ((parts + 511) // 512)
    eq = 2**(split + 1) + 2**(top - split + 1) - 2
    return 8 * count + count // 4 + 224 * rows + 16 * columns + 16 * eq + 32 * (parts + scratch)


def prepare_inputs(args, sizes, layouts):
    directory = args.fixtures.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if build_oracle(args.rust, directory / "build.log", timeout=args.timeout):
        raise SystemExit("Fixture generator build failed. See build.log.")
    oracle = ROOT / "oracle/target/release/bitz-cuda-oracle"
    shapes = sorted({shape(total, layout) for layout in layouts for total in sizes}
                    | {tuple(dimensions) for dimensions in args.shape},
                    key=lambda dims: (sum(dims), dims))
    for t, s in shapes:
        path = fixture_path(directory, t, s, args.pattern)
        if path.exists():
            continue
        tmp = path.with_suffix(".tmp")
        if run([oracle, "prepare", tmp, t, s, args.pattern], path.with_suffix(".log"),
               timeout=args.timeout):
            raise SystemExit(f"Fixture preparation failed. See {path.with_suffix('.log')}.")
        tmp.replace(path)
        print(path, flush=True)


def fixture_path(directory, t, s, pattern):
    return directory / f"r{t}-c{s}-p{pattern}.bin"


class Campaign:
    def __init__(self, args):
        self.args = args
        self.deadline = time.monotonic() + args.budget_minutes * 60 if args.budget_minutes else None
        self.directory = args.output.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ)
        for key in ("BITZ_PREPACK", "BITZ_CHECK_API", "BITZ_REQUIRE_LOOKAHEAD",
                    "BITZ_ZERO_POINT", "BITZ_PROFILE", "BITZ_TIMING", "BITZ_SKIP_BATCH", "BITZ_WARMUPS"):
            self.env.pop(key, None)
        if args.cpu_threads:
            self.env["RAYON_NUM_THREADS"] = str(args.cpu_threads)
        self.env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        self.gpu_id = self.env["CUDA_VISIBLE_DEVICES"].split(",")[0]
        if args.prebuilt:
            self.bench = args.prebuilt.resolve() / "gkr-bench"
            self.oracle = args.prebuilt.resolve() / "bitz-cuda-oracle"
            for binary in (self.bench, self.oracle):
                if not binary.is_file() or not os.access(binary, os.X_OK):
                    raise SystemExit(f"Missing prebuilt executable: {binary}")
        else:
            self.bench = ROOT / "build" / args.arch / "gkr-bench"
            self.oracle = ROOT / "oracle/target/release/bitz-cuda-oracle"
        self.state = self.directory / "campaign.json"
        identity = {
            "source": fingerprint(), "host": platform.node(), "arch": args.arch,
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "cpu_quota": read_optional("/sys/fs/cgroup/cpu.max"),
            "memory_limit": read_optional("/sys/fs/cgroup/memory.max"),
            "gpu": metadata(["nvidia-smi", "-i", self.gpu_id,
                             "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader,nounits"]),
            "visible_devices": self.env["CUDA_VISIBLE_DEVICES"],
            "cpu": metadata(["lscpu"]),
            "nvcc": metadata(["nvcc", "--version"]),
            "nsys": metadata(["nsys", "--version"]),
            "upstream": metadata(["git", "-C", ROOT / "../world-bitz-cpu/.upstream", "rev-parse", "HEAD"]),
            "settings": {key: getattr(args, key) for key in
                         ("min_log", "max_log", "step", "reps", "cpu_reps", "large_cpu_reps",
                          "large_log", "pattern", "rust", "margin", "shape", "full")},
            "cpu_threads": self.env.get("RAYON_NUM_THREADS"),
            "upstream_diff": hashlib.sha256((metadata([
                "git", "-C", ROOT / "../world-bitz-cpu/.upstream", "diff", "--binary", "HEAD"
            ]) or "").encode()).hexdigest(),
        }
        if args.prebuilt:
            identity["binaries"] = {
                binary.name: hashlib.sha256(binary.read_bytes()).hexdigest()
                for binary in (self.bench, self.oracle)
            }
        if self.state.exists():
            self.data = json.loads(self.state.read_text())
            if self.data["environment"] != identity:
                raise SystemExit("Source, host or benchmark settings changed. Use a new result directory.")
        else:
            self.data = {"environment": identity, "cases": {}}
            self.save()

    def save(self):
        safe_write(self.state, self.data)

    def call(self, command, log, env):
        timeout = self.args.timeout
        if self.deadline:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise BudgetExhausted
            timeout = min(timeout, remaining)
        status = run(command, log, env, timeout)
        if self.deadline and time.monotonic() >= self.deadline and status != 0:
            raise BudgetExhausted
        return status

    def measured(self, case, key, action):
        cached = case.get(key)
        if cached is not None and (cached.get("status") == "ok" or not self.args.retry_failed):
            return cached
        try:
            entry = action()
        except (OSError, ValueError, sqlite3.Error) as exc:
            entry = {"status": "failed", "reason": str(exc)}
        case[key] = entry
        self.save()
        return entry

    def case(self, total, layout):
        t, s = shape(total, layout) if isinstance(layout, str) else layout
        path = self.directory / f"r{t}-c{s}"
        path.mkdir(exist_ok=True)
        case = self.data["cases"].setdefault(path.name, {"row_log": t, "column_log": s})
        return case, path

    def cpu(self, case, path):
        def measure():
            t, s = case["row_log"], case["column_log"]
            memory = metadata(["nvidia-smi", "-i", self.gpu_id,
                               "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
            if memory and memory.isdecimal() and int(memory) * 2**20 < expected_gpu_bytes(t, s):
                return {"status": "skipped", "reason": "GPU memory", "detail": "single-round buffers exceed free GPU memory"}
            limit = read_optional("/sys/fs/cgroup/memory.max")
            if limit and limit.strip().isdecimal() and int(limit) < 8 * 2**(t + s):
                return {"status": "skipped", "reason": "CPU memory", "detail": "World CPU arena exceeds the host cgroup limit"}
            fixture, export = path / "fixture.bin", path / "cpu.bin"
            if self.args.fixtures and not fixture.exists():
                prepared = fixture_path(self.args.fixtures.resolve(), t, s, self.args.pattern)
                if prepared.is_file():
                    fixture.symlink_to(prepared)
            reps = self.args.large_cpu_reps if t + s >= self.args.large_log else self.args.cpu_reps
            log = path / "cpu.log"
            command = [self.oracle, "bench-cpu", fixture, export, case["row_log"],
                       case["column_log"], self.args.pattern, reps]
            if self.call(command, log, self.env) or not fixture.exists() or not export.exists():
                return {"status": "failed", "log": str(log)}
            samples = read_samples(log, "cpu_sample=")
            first, *warm = samples
            if len(warm) != reps:
                raise ValueError("incomplete CPU sample set")
            return {"status": "ok", "first_ms": first["wall_ms"], "samples": warm,
                    "wall": stats([x["wall_ms"] for x in warm]),
                    "stages": {key: stats([x[key] for x in warm])
                               for key in ("tree_ms", "rounds_ms", "weights_ms")}}
        return self.measured(case, "cpu", measure)

    def gpu_args(self, case, path, name, export, reps):
        tail, ahead, packed = SETTINGS[name]
        env = dict(self.env)
        if packed:
            env["BITZ_PREPACK"] = "1"
        if not self.args.full:
            env["BITZ_SKIP_BATCH"] = "1"
            env["BITZ_WARMUPS"] = "1"
        return [self.bench, case["row_log"], case["column_log"], reps, tail, ahead,
                path / "fixture.bin", export], env

    def gpu(self, case, path, name):
        def measure():
            export, log = path / f"{name}.bin", path / f"{name}.log"
            command, env = self.gpu_args(case, path, name, export, self.args.reps)
            if self.call(command, log, env) or not export.exists():
                reason = "gpu-memory" if "out of memory" in log.read_text().lower() else "execution"
                return {"status": "failed", "reason": reason, "log": str(log)}
            if not filecmp.cmp(path / "cpu.bin", export, shallow=False):
                return {"status": "failed", "reason": "CPU/CUDA export mismatch", "log": str(log)}
            samples = read_samples(log, "gpu_sample=")
            if len(samples) != self.args.reps:
                raise ValueError("incomplete GPU sample set")
            metrics = read_samples(log, "row_log=")[-1]
            if self.args.full:
                metrics.update(read_samples(log, "gpu_batch=")[-1])
            return {"status": "ok", "wall": stats([sample["wall_ms"] for sample in samples]),
                    "device": stats([sample["device_ms"] for sample in samples]),
                    "first_ms": metrics["first_ms"] + metrics["plan_ms"] + metrics["prepack_ms"],
                    "first_replay_ms": metrics["first_ms"], "metrics": metrics, "samples": samples}
        return self.measured(case, name, measure)

    def best(self, case):
        choices = {key: case[key] for key, (_, ahead, packed) in SETTINGS.items()
                   if packed and case.get(key, {}).get("status") == "ok"
                   and (not ahead or case[key]["metrics"]["lookahead_steps"] > 0)}
        best = min(choices, key=lambda key: choices[key]["wall"]["median_ms"], default=None)
        if best is not None and "single" in choices and decision(
                choices["single"]["wall"], choices[best]["wall"], self.args.margin) != "faster":
            return "single"
        return best

    def compare(self, total, layout, names=None):
        if names is None:
            names = ("single", "ahead", "raw") if self.args.full else ("single",)
        case, path = self.case(total, layout)
        if self.cpu(case, path)["status"] == "ok":
            for name in names:
                outcome = self.gpu(case, path, name)
                if name == "single" and outcome.get("reason") in {"execution", "CPU/CUDA export mismatch"}:
                    raise SystemExit(f"Baseline GPU run failed. See {outcome['log']}.")
                print(f"{layout} {path.name} {name} {outcome['status']}", flush=True)
        key = self.best(case)
        wall = decision(case["cpu"]["wall"], case[key]["wall"], self.args.margin) if key else "failed"
        ahead = case.get("ahead", {})
        plain = case.get("single", {})
        optimization = ("unavailable" if ahead.get("status") != "ok" or plain.get("status") != "ok"
                        else "inactive" if not ahead["metrics"]["lookahead_steps"]
                        else decision(plain["wall"], ahead["wall"], self.args.margin))
        capacity = ("fits" if key else "gpu-memory" if case["cpu"].get("reason") == "GPU memory"
                    or case.get("single", {}).get("reason") == "gpu-memory" else "unknown")
        return case, path, (wall, optimization, capacity)

    def profile(self, case, path, name):
        def measure():
            prefix = path / f"profile-{name}"
            report, sql = prefix.with_suffix(".nsys-rep"), prefix.with_suffix(".sqlite")
            log, export = prefix.with_suffix(".log"), prefix.with_suffix(".bin")
            command, env = self.gpu_args(case, path, name, export, 1)
            nsys = shutil.which("nsys")
            env["BITZ_TIMING"] = "1"
            capture_warning = None
            if nsys:
                status = self.call([nsys, "profile", "--trace=cuda", "--cuda-graph-trace=node",
                              "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                              "--force-overwrite=true", "-o", prefix, *command],
                             log, {**env, "BITZ_PROFILE": "1"})
                if status:
                    capture_warning = str(log)
                    log = prefix.with_suffix(".timing.log")
            if not nsys or capture_warning:
                if self.call(command, log, env):
                    return {"status": "failed", "log": str(log)}
            if not filecmp.cmp(path / "cpu.bin", export, shallow=False):
                return {"status": "failed", "reason": "profiled CUDA export mismatch", "log": str(log)}
            result = {"status": "ok", "diagnostics": read_samples(log, "gpu_diagnostics=")[-1]}
            if nsys and not capture_warning:
                export_log = prefix.with_suffix(".export.log")
                if self.call([nsys, "export", "--type=sqlite", "--force-overwrite=true", "-o", sql, report],
                       export_log, self.env):
                    capture_warning = str(export_log)
                else:
                    try:
                        result.update(kernel_breakdown(sql))
                    except (sqlite3.Error, ValueError) as exc:
                        capture_warning = str(exc)
            if capture_warning:
                result["nsys_warning"] = capture_warning
            return result
        return self.measured(case, f"profile-{name}", measure)

    def sweep(self, sizes, layouts):
        if not self.args.prebuilt:
            if self.call(["make", f"CUDA_ARCH={self.args.arch}"], self.directory / "build-cuda.log",
                         self.env):
                raise SystemExit("CUDA build failed. See build-cuda.log.")
            if self.call(["cargo", f"+{self.args.rust}", "build", "--release", "--manifest-path", "oracle/Cargo.toml",
                          "--target-dir", "oracle/target"], self.directory / "build-cpu.log", self.env):
                raise SystemExit("World CPU benchmark build failed. See build-cpu.log.")

        anchors = []
        transitions = []
        coarse = {layout: {} for layout in layouts}
        for total in sizes:
            for layout in layouts:
                coarse[layout][total] = self.compare(total, layout)
        for layout, samples in coarse.items():
            boundaries = (("cpu-vs-gpu", ({"faster", "slower"},)),
                          ("single-vs-ahead", ({"faster", "slower"}, {"inactive", "faster"},
                                               {"inactive", "slower"})),
                          ("capacity", ({"fits", "gpu-memory"},)))
            for index, (axis, endpoints) in enumerate(boundaries):
                for lo, hi in zip(sizes, sizes[1:]):
                    left, right = samples[lo][2][index], samples[hi][2][index]
                    if {left, right} not in endpoints:
                        continue
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if mid not in samples:
                            samples[mid] = self.compare(mid, layout)
                        middle = samples[mid][2][index]
                        if middle == left:
                            lo = mid
                        elif middle == right:
                            hi = mid
                        else:
                            break
                    transitions.append({"layout": layout, "comparison": axis, "logs": [lo, hi],
                                        "endpoint_results": [left, right]})
            live = [(total, case, path, result) for total, (case, path, result) in samples.items()
                    if self.best(case)]
            if live:
                anchors.append(max(live, key=lambda entry: entry[0]))
                near = [entry for entry in live if entry[3][0] != "faster"]
                if near:
                    anchors.append(max(near, key=lambda entry: entry[0]))

        for dimensions in self.args.shape:
            total = sum(dimensions)
            case, path, result = self.compare(total, tuple(dimensions))
            if self.best(case):
                anchors.append((total, case, path, result))

        seen = set()
        selected = []
        ordered_anchors = sorted(anchors, key=lambda item: -item[0])
        winners = [item for item in ordered_anchors if item[3][0] == "faster"]
        other = [item for item in ordered_anchors if item[3][0] != "faster"]
        for _, case, path, result in other[:1] + winners[:1] + ordered_anchors:
            if path in seen:
                continue
            seen.add(path)
            selected.append((case, path))
            if self.args.full:
                for name in ("short-tail", "mid-tail", "early-ahead", "late-ahead"):
                    self.gpu(case, path, name)
        if not self.args.full:
            # Keep the single-round results at all sizes. Revisit the largest
            # case and the closest CPU comparison rather than tuning every shape.
            selected = selected[:2]
            for case, path in selected:
                self.gpu(case, path, "ahead")
            if selected:
                self.gpu(*selected[0], "raw")

        profiles = [(case, path, self.best(case)) for case, path in selected]
        for case, path in selected:
            best = self.best(case)
            for alt in ("single", "ahead"):
                measured = case.get(alt, {})
                if alt != best and measured.get("status") == "ok" and (
                        alt != "ahead" or measured["metrics"]["lookahead_steps"]):
                    profiles.append((case, path, alt))
        for case, path, name in profiles[:self.args.profiles]:
            self.profile(case, path, name)
        profiled = min(len(profiles), self.args.profiles)
        self.data["transitions"] = transitions
        self.data.pop("stopped_for_budget", None)
        self.data["profiling"] = "attempted" if profiled else "not captured"
        self.save()

    def report(self):
        lines = ["# World BitZ GKR campaign", "",
                 "CPU and CUDA use the same World fixture. Every successful CUDA export matched the CPU "
                 "export byte for byte. Wall comparisons use median single-proof latency. CUDA batch "
                 "and device timings and sample variation are in campaign.json. Batch timing is available "
                 "in full mode. Large CPU baselines with one warm sample are provisional.", ""]
        ordered = sorted(self.data["cases"].items(), key=lambda item: (
            item[1]["row_log"] + item[1]["column_log"], item[1]["row_log"]))
        for name, case in ordered:
            cpu, best = case.get("cpu", {}), self.best(case)
            if not best:
                lines.append(f"- {name}: no verified CUDA comparison. CPU status {cpu.get('status')}."
                             " See the per-case logs.")
                for key in ("cpu", "single", "ahead", "raw"):
                    entry = case.get(key, {})
                    if entry.get("status") in {"failed", "skipped"}:
                        lines.append(f"  {key}: {entry.get('reason', entry.get('log'))}.")
                continue
            gpu = case[best]
            result = decision(cpu["wall"], gpu["wall"], self.args.margin)
            speedup = cpu['wall']['median_ms'] / gpu['wall']['median_ms']
            confidence = ", one warm CPU sample" if len(cpu["samples"]) == 1 else ""
            lines.append(f"- {name}: CPU {cpu['wall']['median_ms']:.3f} ms, CUDA {best} "
                         f"{gpu['wall']['median_ms']:.3f} ms, {speedup:.2f}× CPU/CUDA ({result}{confidence}). "
                         f"First CPU {cpu['first_ms']:.3f} ms, first CUDA including plan and pack "
                         f"{gpu['first_ms']:.3f} ms. Resident GPU memory delta {gpu['metrics'].get('resident_mib', 0):.1f} MiB.")
            savings = cpu["wall"]["median_ms"] - gpu["wall"]["median_ms"]
            startup = gpu["first_ms"] - cpu["first_ms"]
            if result == "faster":
                count = 1 if startup < 0 else math.floor(startup / savings) + 2
                lines.append(f"  Estimated first cumulative CUDA win after {count} opening(s) on the same table.")
            raw = case.get("raw", {})
            if raw.get("status") == "ok":
                raw_result = decision(cpu["wall"], raw["wall"], self.args.margin)
                lines.append(f"  Resident CUDA with repeated packing {raw['wall']['median_ms']:.3f} ms ({raw_result}).")
            for key in sorted(case):
                entry = case[key]
                if key.startswith("profile-") and entry.get("status") == "ok":
                    ranks = sorted(entry.get("groups_ms", {}).items(), key=lambda item: -item[1])
                    if ranks:
                        lines.append(f"  {key}: " + ", ".join(f"{label} {ms:.3f} ms" for label, ms in ranks))
                    values = entry["diagnostics"]
                    lines.append(f"  {key} internal: SHAKE and absorb {values['shake_ms']:.3f} ms, "
                                 f"final reduction {values['finish_reduce_ms']:.3f} ms, "
                                 f"tail arithmetic {values['tail_arithmetic_ms']:.3f} ms.")
                    if entry.get("nsys_warning"):
                        lines.append(f"  Nsight warning: {entry['nsys_warning']}.")
                elif isinstance(entry, dict) and entry.get("status") == "failed":
                    lines.append(f"  {key}: {entry.get('reason', entry.get('log'))}.")
        lines += ["", "## Decision", ""]
        transitions = self.data.get("transitions", [])
        for item in transitions:
            lines.append(f"- {item['layout']} {item['comparison']} changes between log sizes "
                         f"{item['logs'][0]} and {item['logs'][1]} ({'/'.join(item['endpoint_results'])}).")
        if not transitions:
            lines.append("- No bracketed win/loss transition at the sampled sizes.")
        wins = []
        bottlenecks = {}
        for name, case in ordered:
            best = self.best(case)
            if best and decision(case["cpu"]["wall"], case[best]["wall"], self.args.margin) == "faster":
                wins.append(name)
            if best:
                profile = case.get(f"profile-{best}", {})
                if profile.get("groups_ms"):
                    label = max(profile["groups_ms"], key=profile["groups_ms"].get)
                    bottlenecks.setdefault(label, []).append(name)
        if wins:
            lines.append("- Carry the verified CUDA-winning configurations into the combined "
                         f"opening-prefix benchmark. Winning shapes: {', '.join(wins)}.")
        else:
            lines.append("- The verified samples do not establish a CUDA win. Use the measured "
                         "kernel breakdown to choose the first GKR bottleneck to fix.")
        next_steps = {
            "pack/tree": "Compare the prepacked replay with the raw replay, then optimize the upper-tree passes.",
            "equality weights": "Reduce equality-table passes and launch count before tuning sumcheck arithmetic.",
            "compressed rounds": "Profile key distribution, shared-memory conflicts and the first dense bind.",
            "dense rounds": "Tune the dense tile size and check register pressure and global-memory traffic.",
            "lookahead": "Keep single-round as the baseline and compare lookahead arithmetic and partial traffic.",
            "reduction / SHAKE": "Use the internal timings to choose between final reduction and SHAKE.",
            "tail": "Use the internal timings to compare tail arithmetic and transcript cost, then tune the handover.",
            "handoff weights": "Profile fused equality-factor output and final write bandwidth.",
            "between kernel nodes": "Reduce graph node count or fuse adjacent dependent passes.",
        }
        for label, names in bottlenecks.items():
            lines.append(f"- Largest profiled cost for {', '.join(names)} was {label}. "
                         f"{next_steps.get(label, 'Inspect the individual kernel totals in campaign.json.')}")
        if not bottlenecks:
            lines.append("- No usable Nsight breakdown for a selected configuration. See profiler logs "
                         "or the nsys version in campaign.json.")
        lines.append("- Scope: resident GKR through factored weights. Input transfers and the rest of opening "
                     "are outside these timings.")
        (self.directory / "report.md").write_text("\n".join(lines) + "\n")
        print(self.directory / "report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", default=os.environ.get("CUDA_ARCH", "sm_100"))
    parser.add_argument("--rust", default=os.environ.get("BITZ_RUST_TOOLCHAIN", "1.97.1"))
    parser.add_argument("--min-log", type=int, default=20)
    parser.add_argument("--max-log", type=int, default=28)
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5, help="GPU samples per selected configuration")
    parser.add_argument("--cpu-reps", type=int, default=3, help="warm CPU samples")
    parser.add_argument("--large-cpu-reps", type=int, default=1, help="warm CPU samples for large shapes")
    parser.add_argument("--large-log", type=int, default=32)
    parser.add_argument("--profiles", type=int, default=1)
    parser.add_argument("--budget-minutes", type=float, default=60, help="campaign wall-time limit, 0 disables it")
    parser.add_argument("--fixtures", type=Path, help="directory of pre-generated World fixtures")
    parser.add_argument("--prebuilt", type=Path, help="directory containing both compiled benchmark binaries")
    parser.add_argument("--prepare-only", action="store_true", help="prepare coarse and explicit fixtures on CPU")
    parser.add_argument("--full", action="store_true", help="also benchmark and tune all GPU variants")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--pattern", type=int, default=0, choices=range(4))
    parser.add_argument("--shape", nargs=2, type=int, action="append", default=[],
                        metavar=("ROW_LOG", "COLUMN_LOG"), help="extra deployment shape")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per subprocess")
    parser.add_argument("--margin", type=float, default=0.03, help="relative decision threshold")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--plan", action="store_true", help="list coarse cases without running anything")
    args = parser.parse_args()
    if not 20 <= args.min_log <= args.max_log <= 35 or args.step < 1 or args.reps < 3:
        parser.error("use 20 <= min-log <= max-log <= 35, step >= 1 and reps >= 3")
    if min(args.cpu_reps, args.large_cpu_reps) < 1 or not 20 <= args.large_log <= 35:
        parser.error("CPU sample counts must be positive and large-log must be 20..35")
    if not math.isfinite(args.budget_minutes) or args.budget_minutes < 0:
        parser.error("budget-minutes must be nonnegative")
    if args.prepare_only and args.fixtures is None:
        parser.error("--prepare-only requires --fixtures")
    if args.profiles < 0 or args.timeout < 1 or not 0 <= args.margin < 1:
        parser.error("invalid profile count, timeout or decision margin")
    if any(not (7 <= t <= 28 and 7 <= s <= 28 and 20 <= t + s <= 35) for t, s in args.shape):
        parser.error("deployment shape outside World BitZ limits")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("CPU thread count must be positive")
    sizes = sorted({*range(args.min_log, args.max_log + 1, args.step), args.max_log})
    layouts = ("balanced", "few-columns", "many-columns")
    if args.plan:
        for layout in layouts:
            for total in sizes:
                row, column = shape(total, layout)
                print(f"{layout:12} 2^{total}: row_log={row} column_log={column}")
        for row, column in args.shape:
            print(f"deployment   2^{row + column}: row_log={row} column_log={column}")
        return
    if args.prepare_only:
        prepare_inputs(args, sizes, layouts)
        return
    campaign = Campaign(args)
    try:
        campaign.sweep(sizes, layouts)
    except BudgetExhausted:
        campaign.data["stopped_for_budget"] = True
        campaign.save()
        print("Time budget reached. Completed cases are saved. Pod billing continues while it is running.",
              flush=True)
    finally:
        campaign.report()


if __name__ == "__main__":
    main()
