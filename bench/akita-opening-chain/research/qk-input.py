"""Private first-layer inputs and intermediate values for a local prover."""

from pathlib import Path
import sys
import torch

root, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(root / "integrations/vllm/integer_model"))
from integer_model import IntegerModel, Parameters
from integer_model.block_weights import BlockWeights
import numpy as np

torch.set_num_threads(4)
example = root / "examples/accepted-proof"
p = Parameters.read(example / "config/policy.txt")
net = IntegerModel(p, BlockWeights(p, "cpu", blocks="synthetic"), "cpu")
tokens = np.fromfile(example / "example.req", "<i4")[:64].tolist()
k = p.layers[0]
assert (k.kq, k.kk, k.rp, p.cs) == (29, 29, 1, 12)
d = {}


def capture(name, layer, t):
    if layer == 0 and name in ("a", "q", "k", "qw", "kw"):
        d[name] = t.long().clone()


seq = net.new_sequence()
assert net.extend(seq, tokens, record=capture)[60:].tolist() == [336, 473, 346, 199]
net.free(seq)
x = d["a"]
w = torch.cat([net.weights.matrix(n, 0, None).long() for n in ("Wq", "Wk")])
raw = x @ w.T
rot = net._rotary(raw, 0, 0)
q = torch.cat([d["qw"], d["kw"]], 1)
y = torch.cat([d["q"], d["k"]], 1)
assert torch.equal((rot + 2**28) >> 29, q) and torch.equal(y, q.clamp(-2047, 2047))
assert x.abs().max() <= 2047 and w.abs().max() <= 4096
print(
    f"first_layer T={len(x)} X={tuple(x.shape)} W={tuple(w.shape)} wide=[{q.min()},{q.max()}] clamped={int((q != y).sum())}"
)
with (out / "private").open("wb") as f:
    for t in [x, w, raw, rot, q, y]:
        t.numpy().astype("<i8", copy=False).tofile(f)
with (out / "rope").open("wb") as f:
    for t in [net.tables.cos, net.tables.sin]:
        assert t.numel() == 4096
        t.numpy().astype("<i8", copy=False).tofile(f)
