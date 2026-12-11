#!/usr/bin/env python3
"""Count exact rounding and signed-range reductions using public Qwen3 constants."""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

from qwen_shift_cost import ceildiv, digits


def power_of_two_factor(value):
    return (abs(value) & -abs(value)).bit_length() - 1 if value else 24


def reduced_shift(shift, *coefficients):
    return max(0, shift - min(map(power_of_two_factor, coefficients)))


def check_rounding():
    rng = np.random.default_rng(602)
    values = rng.integers(-2**23, 2**23, 2048, dtype=np.int64)
    for shift, coefficients in ((4, (16, 0)), (4, (-8, 8)), (6, (16, 0)),
                                (10, (12, -4)), (24, (-768,)), (24, (0,))):
        v = min(shift, *map(power_of_two_factor, coefficients))
        wide = sum(a * np.roll(values, i) for i, a in enumerate(coefficients))
        narrow = (wide >> v) + (1 << (shift - v - 1) if shift > v else 0)
        np.testing.assert_array_equal((wide + (1 << (shift - 1))) >> shift, narrow >> (shift - v))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check_rounding()
    config = json.loads((args.checkpoint / "config.json").read_text())
    assert config["model_type"] == "qwen3" and not config.get("rope_scaling")
    assert round(config["rms_norm_eps"] * 1024**2 * 4096) >= 65
    path = args.checkpoint / "model.safetensors"
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))

    def gain(name):
        tensor = header[name + ".weight"]
        assert tensor["dtype"] == "BF16"
        raw = np.memmap(path, mode="r", dtype="<u2", offset=8 + size + tensor["data_offsets"][0],
                        shape=tuple(tensor["shape"]))
        return np.floor(1024 * (raw.astype(np.uint32) << 16).view(np.float32) + 0.5).astype(np.int64).tolist()

    width = config["head_dim"]
    heads = config["num_attention_heads"]
    groups = config["num_key_value_heads"]
    result = dict(checkpoint=args.checkpoint.name, activation_bits=24, rms_remainder_bits=24, rms=[], rope=[])
    for layer in range(config["num_hidden_layers"]):
        for name, copies in (("input_layernorm", 1), ("post_attention_layernorm", 1),
                             ("self_attn.q_norm", heads), ("self_attn.k_norm", groups)):
            gains = gain(f"model.layers.{layer}.{name}")
            root = math.isqrt(len(gains))
            ceil_root = root + (root * root != len(gains))
            # |x_i|/root <= (32/31)*sqrt(width)/64. The rounded reciprocal
            # adds at most |x_i|/(2*2^14) before applying the Q10 gain.
            normalized_bound = ceil_root * ceildiv(32 * 1024, 31) + 256
            output_widths = [min(24, (ceildiv(normalized_bound * abs(g), 1024) + 1).bit_length() + 1)
                             for g in gains]
            remainder_widths = [reduced_shift(24, g) for g in gains]
            result["rms"].append(dict(layer=layer + 1, operator=name, copies=copies,
                                      remainder_digit_rows_removed_per_token=(
                                          copies * sum(6 - digits(bits) for bits in remainder_widths)),
                                      signed_output_digit_rows_removed_per_token=(
                                          copies * sum(6 - digits(bits) for bits in output_widths))))
    for tokens in (128, 1024, 2048, 4096):
        angle = np.arange(tokens)[:, None] * config["rope_theta"] ** (-np.arange(0, width, 2) / width)
        co, si = (np.floor(16 * fn(angle) + 0.5).astype(np.int64).ravel().tolist() for fn in (np.cos, np.sin))
        for q, k in ((0, 0), (4, 0), (6, 2), (4, 4), (8, 4), (8, 8)):
            profile = "compact" if q == k == 0 else f"q{q}_k{k}"
            # The same coefficients rotate two coordinates and repeat across heads.
            rows = sum(2 * copies * sum(digits(4 + shift) - digits(reduced_shift(4 + shift, a, b))
                                       for a, b in zip(co, si, strict=True))
                       for copies, shift in ((heads, q), (groups, k)))
            result["rope"].append(dict(tokens=tokens, profile=profile, remainder_digit_rows_removed=rows))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
