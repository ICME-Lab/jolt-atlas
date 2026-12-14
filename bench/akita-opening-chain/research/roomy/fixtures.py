"""Create exact requests from the two upstream examples and independent prompts."""

import hashlib
import struct
import sys
from pathlib import Path

import torch
from integer_model import IntegerModel
from integer_model.block_weights import BlockWeights
from layout import policy


def save(dst, name, raw, answer):
    case = dst / name
    case.mkdir(parents=True, exist_ok=True)
    (case / "request").write_bytes(raw)
    (case / "answer").write_bytes(answer)
    print(
        name,
        64 - struct.unpack_from("<I", raw, 256)[0],
        int.from_bytes(answer, "little"),
        hashlib.sha256(raw).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    flash, dst = map(Path, sys.argv[1:])
    kit = flash / "prover/examples/target_small_f2_roomy"
    example = flash / "examples/accepted-proof"
    save(dst, "roomy", (kit / "own_choices.req").read_bytes(), struct.pack("<I", 284))
    save(
        dst,
        "example",
        (example / "example.req").read_bytes(),
        (example / "example.y").read_bytes(),
    )
    p = policy(kit)
    model = IntegerModel(p, BlockWeights(p, "cpu", blocks="synthetic"), "cpu")
    for name, prompt in [
        ("constant", [1] * 64),
        ("new", [(17 * i * i + 47) % 512 for i in range(16)]),
        ("full", [499]),
    ]:
        ids = prompt.copy()
        seq = model.new_sequence()
        pred = model.extend(seq, ids)
        ids.append(int(pred[-1]))
        while len(ids) < 65:
            ids.append(int(model.extend(seq, ids[-1:])[0]))
        save(
            dst,
            name,
            struct.pack("<66I", *ids[:64], len(prompt) - 1, 64),
            struct.pack("<I", ids[-1]),
        )
