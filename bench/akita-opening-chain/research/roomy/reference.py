"""Reference outputs and routes. Neither verification nor proof timing."""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from integer_model import IntegerModel, Parameters, SyntheticWeights
from integer_model.block_weights import BlockWeights

flash = Path(sys.argv[1])
kit = flash / "prover/examples/target_small_f2_roomy"
example = flash / "examples/accepted-proof"
for file in ("policy.txt", "KL.bin"):
    assert (kit / file).read_bytes() == (example / "config" / file).read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


p = Parameters.read(kit / "policy.txt")
torch.set_num_threads(4)
w = BlockWeights(p, "cpu", blocks="synthetic")
plain = SyntheticWeights(p)
assert torch.equal(
    plain.embedding_rows(torch.arange(512)), w.embedding_rows(torch.arange(512))
)
assert not torch.equal(plain.matrix("Wq", 0), w.matrix("Wq", 0))
control = IntegerModel(p, plain, "cpu")
model = IntegerModel(p, w, "cpu")


def evaluate(path, last):
    raw = path.read_bytes()
    x = struct.unpack("<66I", raw)
    r, h = x[64:]
    assert 0 <= r < h == 64
    ref = list(x[r + 1 : 64]) + [last]
    notes = {}

    def record(name, layer, t):
        if name in ("e_star", "lam"):
            notes[name, layer] = t.cpu().numpy().copy()

    out = model.extend(model.new_sequence(), list(x[:64]), record=record).tolist()
    assert out[r:] == ref, (len(ref), out[r:], ref)
    other = control.extend(control.new_sequence(), list(x[:64])).tolist()[r:]
    assert other != ref
    seq = model.new_sequence()
    next_id = int(model.extend(seq, list(x[: r + 1]))[-1])
    for j, goal in enumerate(ref):
        assert next_id == goal
        if j < len(ref) - 1:
            next_id = int(model.extend(seq, [next_id])[0])
    logits = notes["lam", None][r:]
    assert np.array_equal(logits.argmax(axis=1), ref)
    counts = {
        str(l): np.bincount(notes["e_star", l], minlength=4).tolist()
        for l in range(1, 8, 2)
    }
    return {
        "prompt": r + 1,
        "reply": 64 - r,
        "last": out[-1],
        "sequential": len(ref),
        "plain_last": other[-1],
        "plain_mismatches": sum(i != j for i, j in zip(ref, other, strict=True)),
        "request": sha(raw),
        "ids": sha(struct.pack("<" + "I" * len(ref), *ref)),
        "logits": sha(logits.astype("<i8").tobytes()),
        "max_abs": int(abs(logits).max()),
        "ties": int(
            ((logits == logits.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()
        ),
        "routes": counts,
    }


result = {
    "torch": torch.__version__,
    "numpy": np.__version__,
    "policy": sha((kit / "policy.txt").read_bytes()),
    "kl": sha((kit / "KL.bin").read_bytes()),
    "roomy": evaluate(kit / "own_choices.req", 284),
    "example": evaluate(
        example / "example.req",
        struct.unpack("<I", (example / "example.y").read_bytes())[0],
    ),
}
print(json.dumps(result, indent=2, sort_keys=True))
