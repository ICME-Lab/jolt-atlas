"""Generate the fixed prefix with the pinned integer MLX model.

For each already evaluated row, alternate ordinary and augmented readout.
Validation, including the NumPy control and the 149 digests, is untimed.
"""

import csv
import hashlib
import struct
import sys
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from qwen_nonlinear_search import SearchModel, Setting, qwen

ck, request, registration, out, measure = map(Path, sys.argv[1:])
p, r, *ids = struct.unpack("<II1025I", (request / "request").read_bytes())
assert (p, r) == (24, 1001)
v = 151936
bins = np.fromfile(registration / "model", dtype=np.uint8, offset=398338)
assert len(bins) == v and int(bins.max()) < 10
groups = mx.array(bins)
model = SearchModel(ck, 1024)
model.configure(Setting(norm=14, exp=7, exp_stride=4, rope=4, gate=4, peak127=True))
assert model.scale == 1024 and mx.metal.is_available()

peaks = mx.fast.metal_kernel(
    name="qwen3_cover_maxima",
    input_names=["scores", "label", "bucket", "known"],
    output_names=["reduced"],
    source="""
    threadgroup atomic_int high[10];
    const uint j = thread_position_in_threadgroup.x;
    const uint i = thread_position_in_grid.x;
    if (j<10) atomic_store_explicit(&high[j],(-2147483647 - 1),memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i<151936 && i!=uint(label[0]) && (known[i>>5] & (1u<<(i&31)))==0) {
        atomic_fetch_max_explicit(&high[bucket[i]],int(scores[i]*1024.0f),memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j<10) reduced[10*threadgroup_position_in_grid.x+j]=atomic_load_explicit(&high[j],memory_order_relaxed);
    """,
)

mask = np.zeros(v // 32, dtype=np.uint32)


def mark(i):
    mask[i // 32] |= np.uint32(1 << (i % 32))


def extra(row):
    label = mx.argmax(row, keepdims=True)
    partial = peaks(
        inputs=[row, label, groups, mx.array(mask)],
        grid=(297 * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(297, 10)],
        output_dtypes=[mx.int32],
    )[0]
    values = np.asarray(mx.concatenate([label.astype(mx.int32), mx.max(partial, axis=0)]))
    answer = int(values[0])
    mark(answer)
    return answer, values[1:].astype("<i4", copy=False).tobytes()


# Compile both readouts before timing. Zero all context again afterwards.
warm = mx.zeros(v, dtype=mx.float32)
assert int(mx.argmax(warm).item()) == extra(warm)[0] == 0
mask.fill(0)
active = ids[:p]
for i in active:
    mark(i)
cache = [qwen.KVCache() for _ in range(28)]
digest = [hashlib.sha256() for _ in range(149)]
written = bytearray()
with measure.open("w") as f:
    report = csv.writer(f, lineterminator="\n")
    report.writerow(["step", "first", "inference_ns", "argmax_ns", "augmented_ns"])
    for j in range(r):
        start = perf_counter_ns()
        row = model(active if j == 0 else active[-1:], cache, 1)[0]
        mx.eval(row)
        infer = perf_counter_ns() - start
        for augmented in [j % 2, 1 - j % 2]:
            t = perf_counter_ns()
            if augmented:
                observed, data = extra(row)
                written.extend(data)
                new = perf_counter_ns() - t
            else:
                best = int(mx.argmax(row).item())
                ordinary = perf_counter_ns() - t
        assert observed == best == ids[p + j]
        active.append(best)
        report.writerow([j, j % 2, infer, ordinary, new])
        logits = np.asarray(row) * 1024
        assert np.array_equal(logits, logits.astype("<i4"))
        logits = logits.astype("<i4")
        for i, h in enumerate(digest):
            h.update(logits[i * 1024 : i * 1024 + 1024])
        logits[active] = np.iinfo(np.int32).min
        maxima = np.full(10, np.iinfo(np.int32).min, dtype="<i4")
        np.maximum.at(maxima, bins, logits)
        assert maxima.tobytes() == data
        if (j + 1) % 100 == 0:
            print("checked", j + 1, flush=True)
            f.flush()
assert [s.hexdigest() for s in digest] == (request / "mlx-tiles.sha256").read_text().splitlines()
assert len(written) == 40040
out.write_bytes(written)
print(
    "matching labels",
    r,
    "tile hashes",
    len(digest),
    "peak bytes",
    len(written),
    "sha256",
    hashlib.sha256(written).hexdigest(),
)
