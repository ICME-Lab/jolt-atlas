"""Local public-trace experiment with FlashProve's accepted-proof fixture."""

from pathlib import Path
import hashlib
import struct
import sys
import numpy as np
import torch

root, out = map(Path, sys.argv[1:3])
reference_run = len(sys.argv) == 3
sys.path.insert(0, str(root / "integrations/vllm/integer_model"))
from integer_model import IntegerModel, Parameters, model
from integer_model.block_weights import BlockWeights
from g_calls import write_calls, attention_calls

torch.set_num_threads(4)
example = root / "examples/accepted-proof"
p = Parameters.read(example / "config/policy.txt")
request = np.fromfile(example / "example.req", "<i4")
tokens = request[: p.T].tolist()
start, end = request[p.T :]
(answer,) = np.fromfile(example / "example.y", "<i4")
expected = tokens[start + 1 :] + [int(answer)]
assert (p.L, p.T, start, end) == (8, 64, 60, 64)
net = IntegerModel(p, BlockWeights(p, "cpu", blocks="synthetic"), "cpu")
outputs = []
original = model.exact_product


def record(x, w):
    y = original(x, w)
    # Routed down projection is added in place after this call.
    outputs.append(y.clone())
    return y


def run(product):
    seq = net.new_sequence()
    notes = {}
    model.exact_product = product
    try:
        ids = net.extend(
            seq, tokens, record=lambda n, l, t: notes.update({(n, l): t.clone()})
        )
        assert ids[start:end].tolist() == expected
        return notes
    finally:
        net.free(seq)
        model.exact_product = original


products = {}
product = net._product


def named(x, name, outputs, layer=None, expert=None):
    global owner, layer_index
    layer_index = layer
    owner = 4 if layer is None else 2 * (layer // 4)
    try:
        y = product(x, name, outputs, layer, expert)
    finally:
        owner = None
    products[name, layer, expert] = y.clone()
    return y


net._product = named
if reference_run:
    reference = run(record)
    print(f"layers={p.L} tokens={p.T} checked={expected} products={len(outputs)}")
    for bad, name in enumerate(["trace", "changed"]):
        with (out / (name + ".y")).open("wb") as f:
            for i, y in enumerate(outputs):
                public = y.clone()
                if bad and i == 0:
                    public[0, 0] += 1
                public.numpy().astype("<i8", copy=False).tofile(f)
    outputs.clear()

for bad, name in enumerate(["trace", "changed"]):
    pairs = []
    owners = []
    public = np.fromfile(out / (name + ".y"), "<i8")
    cursor = 0
    products.clear()
    count = 0
    with (out / (name + ".bin")).open("wb") as f:

        def replay(x, w):
            global count, cursor
            owners.append(owner if owner is not None else 2 * (layer_index // 4) + 1)
            size = len(x) * len(w)
            y = torch.from_numpy(public[cursor : cursor + size].copy()).reshape(
                len(x), len(w)
            )
            assert ((y > -(2**53)) & (y < 2**53)).all()
            cursor += size
            if len(x) == 128:
                pairs.append((x.clone(), y.clone()))
            count += 1
            f.write(struct.pack("<III", len(x), len(w), x.shape[1]))
            for t in (x, w, y):
                t.numpy().astype("<i8", copy=False).tofile(f)
            return y

        observed = run(replay)
    (out / (name + ".owners")).write_bytes(bytes(owners))
    assert cursor == public.size and count == 141
    if reference_run:
        assert observed.keys() == reference.keys()
        assert all(torch.equal(v, observed[k]) for k, v in reference.items())
        print(f"identical_tensors={len(observed)}")
    print(f"public_product_bytes={public.nbytes} replay_products={count}")
    print(
        f"changed_first_q_product={int(bad)} "
        f"logits_sha256={hashlib.sha256(observed['lam', None].numpy().tobytes()).hexdigest()}"
    )
    write_calls(
        net,
        observed,
        products,
        example / "config/policy.txt",
        out / (name + ".bin.calls"),
    )
    attention_calls(net, observed, pairs, out / (name + ".bin.calls"))
