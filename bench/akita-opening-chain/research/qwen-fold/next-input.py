"""Reference 24 distinct WikiText-2 inputs and two reclassified controls.

The output is the model's own next token, never the held-out corpus token.
No published prompt text or model tensors are required for the verifier.
"""

import csv
import hashlib
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from qwen_nonlinear_search import SearchModel, Setting, qwen
from transformers import AutoTokenizer

ck, text_file, root, result = [Path(x).absolute() for x in sys.argv[1:]]
assert mx.metal.is_available()
assert hashlib.sha256(text_file.read_bytes()).hexdigest() == (
    "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
)
tok = AutoTokenizer.from_pretrained(ck, local_files_only=True)
text = "\n\n".join(pq.read_table(text_file, columns=["text"])["text"].to_pylist())
tokens = tok.encode(text, add_special_tokens=False, verbose=False)
assert len(tokens) > 24 * 1024
model = SearchModel(ck, 1024)
model.configure(Setting(norm=14, exp=7, exp_stride=4, rope=4, gate=4, peak127=True))


def scores(ids, chunk):
    kv = [qwen.KVCache() for _ in range(28)]
    for start in range(0, 1024, chunk):
        end = start + chunk
        row = model(ids[start:end], kv, int(end == 1024))
    v = np.asarray(row[0]) * 1024
    assert v.shape == (151936,) and np.array_equal(v, v.astype("<i4"))
    return v.astype("<i4")


inputs = {}
for case, original in [("prefix", "p1001"), ("stop", "p1024")]:
    _, _, *ids = struct.unpack("<II1025I", (root / original / "request").read_bytes())
    inputs[case] = ids[:-1], ids[-1]
for i in range(24):
    inputs[f"wiki{i:02}"] = tokens[1024 * i : 1024 * (i + 1)], None
assert len({tuple(v) for v, _ in inputs.values()}) == 26

with result.open("w") as out:
    table = csv.writer(out, lineterminator="\n")
    table.writerow(["case", "unique_ids", "winner", "ties", "request_sha256", "scores_sha3_256"])
    for name, (prompt, reference) in inputs.items():
        # Two prefill orders must produce the same entire score array.
        v = scores(prompt, 128)
        assert np.array_equal(v, scores(prompt, 1024))
        top = int(np.argmax(v))
        assert reference is None or top == reference
        folder = root / "pnext" / name
        folder.mkdir(exist_ok=True)
        raw = struct.pack("<II1025I", 1024, 1, *prompt, top)
        (folder / "request").write_bytes(raw)
        record = [
            name, len(set(prompt)), top, int(np.sum(v == v[top])),
            hashlib.sha256(raw).hexdigest(), hashlib.sha3_256(v.tobytes()).hexdigest(),
        ]
        table.writerow(record)
        print(*record, flush=True)
        out.flush()
