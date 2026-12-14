"""Fixed 512 by 512 layout for FlashProve's 64-position block synthetic kit."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from integer_model import Parameters, SyntheticWeights
from integer_model.block_weights import BlockWeights

FILES = {
    "policy.txt": "8d9ae1dda2e503550cafade93c54c1b8ecc8eb4b6dab3b843c72a478bb892d2f",
    "KL.bin": "b8fb55ed7c70c4cdc7bac01e804dd0dc79349022ba7972957c7e50a29dc974a2",
}
S = 512
N = 64


def policy(kit):
    return Parameters.read(Path(kit) / "policy.txt", sha256=FILES)


def tiles(p):
    """Key, start of output rows, start of input columns and target of the sum."""
    keys = []
    for layer in range(8):
        for name in ["Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd"]:
            keys.append(((name, layer, None), 0, 0, len(keys)))
            if not p.has_experts(layer):
                if name in ("Wg", "Wu"):
                    keys.append(((name, layer, None), S, 0, len(keys)))
                if name == "Wd":
                    keys.append(((name, layer, None), 0, S, len(keys) - 1))
        if p.has_experts(layer):
            shared = len(keys) - 1
            keys.append((("Wr", layer, None), 0, 0, len(keys)))
            for e in range(4):
                for name in ["Wgr", "Wur", "Wdr"]:
                    keys.append(
                        ((name, layer, e), 0, 0, shared if name == "Wdr" else len(keys))
                    )
    keys.append((("Wh", None, None), 0, 0, len(keys)))
    if len(keys) != 121:
        raise ValueError("unsupported geometry")
    return keys


def register(kit, folder):
    torch.set_num_threads(4)
    p = policy(kit)
    model = BlockWeights(p, "cpu", blocks="synthetic")
    ids = torch.arange(512)
    if not torch.equal(
        model.embedding_rows(ids), SyntheticWeights(p).embedding_rows(ids)
    ):
        raise ValueError("embedding")
    lo = hi = total = 0
    digest = hashlib.sha256()
    with (Path(folder) / "matrix.i16").open("wb") as dest:
        for key, j, k, _ in tiles(p):
            block = model.matrix(*key)[j : j + S, k : k + S].numpy()
            lo, hi = min(lo, int(block.min())), max(hi, int(block.max()))
            if lo < -4096 or hi > 4095 or block.shape[1] != S:
                raise ValueError("weight extent")
            total += block.size
            data = np.zeros((S, S), dtype="<i2")
            data[: block.shape[0]] = block
            raw = data.tobytes()
            digest.update(raw)
            dest.write(raw)
    print(
        "actual",
        total,
        "padded",
        len(tiles(p)) * S * S,
        "min",
        lo,
        "max",
        hi,
        "sha256",
        digest.hexdigest(),
    )


if __name__ == "__main__":
    import sys

    register(*sys.argv[1:])
