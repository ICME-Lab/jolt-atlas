import collections
import re
import statistics
import sys
from pathlib import Path

units = {"ns": 1e-6, "µs": 1e-3, "μs": 1e-3, "us": 1e-3, "ms": 1, "s": 1e3}
for source in map(Path, sys.argv[1:]):
    measurements = collections.defaultdict(dict)
    spans = collections.defaultdict(list)
    section = None
    for line in source.read_text().splitlines():
        if line.startswith("phase "):
            parts = line.split()
            section = " ".join(parts[1:3]) if parts[1] == "abc" else parts[1]
            seen = collections.Counter()
        if line.startswith(("three_verified ", "baseline_exact_commitments=", "carry ")):
            print(line)
        if line.startswith("measurement "):
            _, label, *fields = line.split()
            row = dict(item.split("=", 1) for item in fields)
            measurements[label][row.pop("sample")] = row
        span = re.search(r"opening_(\w+): close.*?time\.busy=([\d.]+)\s*(ns|µs|μs|us|ms|s)", line)
        if span and section:
            label, n, unit = span.groups()
            seen[label] += 1
            spans[section, label, seen[label]].append(float(n) * units[unit])
    print(source.name)
    if all(measurements.get(label) for label in ("AB", "A", "B")):
        for field in ("proof_bytes", "prove_s", "verify_s"):
            separate = statistics.median(
                float(row[field]) + float(measurements["B"][sample][field])
                for sample, row in measurements["A"].items()
            )
            chained = statistics.median(float(row[field]) for row in measurements["AB"].values())
            print(f"{field} separate={separate:.6f} chained={chained:.6f} saved={100*(1-chained/separate):.2f}%")
    for (section, label, index), samples in spans.items():
        print(f"phase {section} {label}[{index}] median_ms={statistics.median(samples):.4f}")
    print()
