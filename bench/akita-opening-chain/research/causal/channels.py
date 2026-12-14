"""Measure public channel lists on already verified packets. No statement changes."""
import csv
import hashlib
import struct
from pathlib import Path
import subprocess
import sys
import tempfile

import blosc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from traffic import trial

codec, root, out = (Path(arg).resolve() for arg in sys.argv[1:4])
blosc.set_nthreads(4)
source = Path(__file__).resolve().parents[2] / "results"
variant_name = sys.argv[4] if sys.argv[4:5] in (["rows"], ["selected"], ["counts"]) else "grouped"
results_dir = {"rows": "norm-rows", "selected": "selected-keys", "counts": "multiplicities", "grouped": "grouped"}[variant_name]
with (source / results_dir / "compare.csv").open() as f:
    packets = {r["case"]: r for r in csv.DictReader(f)}
names = sys.argv[4+int(variant_name != "grouped"):] or list(packets)
out.mkdir(parents=True, exist_ok=True)


def probe(file, op, alt):
    mode = variant_name if variant_name != "grouped" and part == "qa" else part
    if variant_name == "counts" and part == "state":
        mode = "count-state"
    return subprocess.check_output([codec, str(t), mode, file, op, alt], text=True).strip()


def shuffle(file):
    size, _, _, digest = trial(file, "shuffle", inflated)
    assert inflated.read_bytes() == file.read_bytes()
    return size, digest


with tempfile.TemporaryDirectory() as tmp, (out/"planes.csv").open("x") as pf, (out/"transport.csv").open("x") as tf:
    results = csv.writer(pf, lineterminator="\n")
    totals = csv.writer(tf, lineterminator="\n")
    results.writerow(("case part variant height planes original_entries active_channels defaults classes exceptions "
                      "explicit_zeros build_ns direct_ns grouped_ns restore_ns original_B channel_B original_shuffle_B "
                      "channel_shuffle_B direct_mult grouped_mult restored_sha256").split())
    totals.writerow(("case variant original_B transport_B saved_B original_shuffle_B transport_shuffle_B "
                     "shuffle_saved_B nonzeros defaults exceptions classes active_channels direct_mult grouped_mult").split())
    inflated, packed, check = (Path(tmp)/p for p in ("inflated", "packed", "check"))
    # Test a constant, a strict majority with opposite extremes and zeros,
    # a tie and both sides of the sparse list / bitset threshold.
    part = "state"
    test = Path(tmp) / "synthetic"
    for t in (64, 256, 1024):
        high = []
        for i in range(t):
            values = [127, -127 if i <= t//2 else 127 if i == t-1 else 0,
                      -127 if i < t//2 else 127, int(i < t//16), -int(i <= t//16), 0]
            high.extend(((1024*i+c) << 8) + 128+v for c, v in enumerate(values) if v)
        raw = struct.pack(f"<{len(high)+1}I", len(high), *high)
        test.write_bytes(bytes(0 if variant_name=="counts" else 4*65536) + (bytes(8*t) + raw + bytes(4))*57 + b"tail")
        for variant in ("zero", "majority"):
            sizes = list(map(int, probe(test, variant, packed).split(",")))
            assert sizes[2] == 5*57 and sizes[3] == (114 if variant == "majority" else 0)
            assert sizes[6] == (57*(t//2-2) if variant == "majority" else 0)
            probe(packed, "restore", check)
            assert check.read_bytes() == test.read_bytes()
    for name in names:
        r = packets[name]
        t = {"54": 64, "216": 256}.get(r["panel"], 1024)
        d = root / name / "public"
        full = int(r["packet_B"])
        hints, digest = shuffle(d / "hints")
        assert digest == r["hints_sha256"]
        for variant in ("zero", "majority"):
            baseline = full + hints - int(r["hints_B"])
            saved = saved_sh = n = defs = exc = groups = active = 0
            for part in ("state", "qa"):
                original = d / part
                raw, sha = shuffle(original)
                assert sha == r[part + "_sha256"]
                sizes = list(map(int, probe(original, variant, packed).split(",")))
                planes, entries, count, defaults, classes, exceptions, zeros = sizes[:7]
                assert planes == (114 if part == "state" else 3360)
                if variant == "zero":
                    assert defaults == zeros == 0 and entries == exceptions
                assert classes <= exceptions and defaults + exceptions <= entries
                sh, _ = shuffle(packed)
                restore_ns = int(probe(inflated, "restore", check))
                assert check.read_bytes() == original.read_bytes()
                assert hashlib.sha256(check.read_bytes()).hexdigest() == sha
                length = original.stat().st_size
                plen = packed.stat().st_size
                results.writerow([name, part, variant, t, *sizes, restore_ns, length, plen, raw, sh,
                                  2*entries, count+classes+defaults, sha])
                n += entries
                defs += defaults
                exc += exceptions
                groups += classes
                active += count
                saved += length-plen
                baseline += raw-length
                saved_sh += raw-sh
            totals.writerow([name, variant, full, full-saved, saved, baseline, baseline-saved_sh, saved_sh,
                             n, defs, exc, groups, active, 2*n, active+groups+defs])
            print(name, variant, full, full-saved, baseline, baseline-saved_sh, n, defs, exc, groups, flush=True)
