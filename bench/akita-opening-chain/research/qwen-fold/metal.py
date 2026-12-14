"""Compare the proved greedy semantics with the existing Qwen Metal implementation.
PYTHONPATH must include bench. Needs the full local prover fixtures.
"""

import gc
import hashlib
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from qwen_nonlinear_search import SearchModel, Setting, qwen

checkpoint, *fixtures = map(Path, sys.argv[1:])
assert mx.metal.is_available()
print("device", mx.default_device(), flush=True)
model = SearchModel(checkpoint, 32)
model.configure(Setting(norm=14, exp=7, exp_stride=4, rope=4, gate=4, peak127=True))


def cache():
    return [qwen.KVCache() for _ in range(28)]


requests = []
for f in fixtures:
    req = (f / "request").read_bytes()
    p, r = struct.unpack("<II", req[:8])
    ids = np.frombuffer(req[8:], "<u4").tolist()
    # Recover all rounded scores for the comparison. The verifier never does this.
    wins = np.frombuffer((f / "hints").read_bytes()[-4 * r :], "<i4").astype(np.int64)
    start = 28 * 54 * (p + r - 1) * 1024
    if (f / "digits.i8").stat().st_size >= 4 << 24:
        start = 3 << 24
    ds = np.fromfile(f / "digits.i8", np.int8, offset=start, count=149 * r * 9 * 1024)
    digits = ds.reshape(149, r, 9, 1024).astype(np.int64) + 4
    gaps = (digits * (8 ** np.arange(9))[None, None, :, None]).sum(axis=2)
    gaps = gaps.transpose(1, 0, 2).reshape(r, -1)[:, :151936]
    raw = (
        ((wins + 512) // 1024)[:, None] * 1024
        + 511
        - 1024 * (np.arange(151936) < np.array(ids[p:])[:, None])
        - gaps
    )
    scores = (raw + 512) // 1024
    assert np.array_equal(raw[np.arange(r), ids[p:]], wins)
    pre = np.array(model(ids[:-1], cache(), r) * 1024, dtype=np.int64)
    kv = cache()
    prompt = ids[:p]
    rows = []
    for j in range(r):
        out = model(prompt if not j else prompt[-1:], kv, 1)
        rows.append(np.array(out[0] * 1024, dtype=np.int64))
        prompt.append(int(rows[-1].argmax()))
    print(
        "input",
        ids[:p],
        "expected",
        ids[p:],
        "cached",
        prompt[p:],
        "joint",
        pre.argmax(axis=1).tolist(),
        "different",
        np.count_nonzero(np.array(rows) != scores),
        np.count_nonzero(pre != scores),
        "total",
        scores.size,
        "rounded_SHA256",
        hashlib.sha256(scores.astype("<i4").tobytes()).hexdigest(),
        flush=True,
    )
    assert np.array_equal(rows, scores) and np.array_equal(pre, scores) and prompt == ids
    requests.append((p, r, ids))
del model, kv
gc.collect()
mx.clear_cache()
# Separate empirical comparison, without treating BF16 as the proved relation.
reference, _ = load(str(checkpoint))
for p, r, ids in requests:
    predicted = np.array(mx.argmax(reference(mx.array([ids[:-1]]))[0, p - 1 :], axis=-1)).tolist()
    seq = ids[:p]
    for _ in range(r):
        z = reference(mx.array([seq]))
        seq.append(int(mx.argmax(z[0, -1]).item()))
    print(
        "BF16",
        ids[:p],
        "given same prefixes",
        predicted,
        "generated",
        seq[p:],
        "same winners",
        sum(x == y for x, y in zip(predicted, ids[p:])),
        r,
        flush=True,
    )
