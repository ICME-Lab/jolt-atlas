#!/usr/bin/env python3
"""Materialize an exported fp64 Akita public matrix on the benchmark host."""

import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np


def frame(label, data):
    return struct.pack("<Q", len(label)) + label + struct.pack("<Q", len(data)) + data


def expand(seed_file, output):
    meta = seed_file.read_bytes()
    if len(meta) != 41 or meta[8] != 1:
        raise ValueError("expected an Akita SHAKE256 paged matrix seed")
    count, = struct.unpack_from("<Q", meta)
    modulus = 2**64 - 59
    page_size = 4096
    prefix = b"".join(
        frame(key, value)
        for key, value in (
            (b"domain", b"akita/commitment/public-field-stream"),
            (b"derivation", b"shake256-paged-v1"),
            (b"page_field_elements", struct.pack("<Q", page_size)),
            (b"seed", meta[9:]),
            (b"field", modulus.to_bytes(32, "big")),
        )
    )
    with output.open("wb") as matrix:
        for index, start in enumerate(range(0, count, page_size)):
            live = min(page_size, count - start)
            sponge = hashlib.shake_256(prefix + frame(b"page", struct.pack("<Q", index)))
            samples = live
            while True:
                words = np.frombuffer(sponge.digest(8 * samples), dtype="<u8")
                words = words[words < modulus]
                if len(words) >= live:
                    matrix.write(words[:live].tobytes())
                    break
                samples *= 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expand(args.seed, args.output)
