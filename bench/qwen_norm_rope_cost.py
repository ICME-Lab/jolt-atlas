#!/usr/bin/env python3
"""Count Qwen3 Q/K range checks after fusing RMSNorm output rounding and RoPE."""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

from qwen_public_range_cost import reduced_shift
from qwen_shift_cost import ceildiv, digits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("linear_bounds", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    q = 1024
    assert config["model_type"] == "qwen3" and not config.get("rope_scaling")
    assert round(config["rms_norm_eps"] * q*q * 4096) >= 65
    path = args.checkpoint / "model.safetensors"
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))

    def gain(name):
        item = header[name + ".weight"]
        assert item["dtype"] == "BF16"
        raw = np.memmap(path, dtype="<u2", mode="r", shape=tuple(item["shape"]),
                        offset=8 + size + item["data_offsets"][0])
        return np.floor(q * (raw.astype(np.uint32) << 16).view(np.float32) + 0.5).astype(np.int64).tolist()

    width = config["head_dim"]
    head_counts = (config["num_attention_heads"], config["num_key_value_heads"])
    contexts = (128, 1024, 2048, 4096)
    profiles = {"compact": (0, 0), "q6_k2": (6, 2)}
    angles = np.arange(max(contexts))[:, None] * config["rope_theta"] ** (-np.arange(0, width, 2) / width)
    c, s = (np.floor(16 * fn(angles) + 0.5).astype(np.int64) for fn in (np.cos, np.sin))
    # Count positions by public coefficient pair and channel, avoiding
    # a Python loop over every token for every layer.
    multiplicities = {}
    for tokens in contexts:
        multiplicities[tokens] = [
            [(int(a), int(b), int(n)) for (a, b), n in zip(*np.unique(
                np.column_stack((c[:tokens, i], s[:tokens, i])), axis=0, return_counts=True), strict=True)]
            for i in range(width // 2)
        ]
    linear = json.loads(args.linear_bounds.read_text())
    assert linear["checkpoint"] == args.checkpoint.name
    projection = {(r["layer"], r["operator"]): r["max_abs"] for r in linear["qk_bounds"] if r["fraction"] == 10}
    root = math.isqrt(width)
    ceil_root = root + (root * root != width)
    reciprocal = 1 << 14
    norm_bits = 24
    field_margin = ((1 << 64) - 59) // 8
    rows = []
    for layer in range(1, config["num_hidden_layers"] + 1):
        gains = [gain(f"model.layers.{layer-1}.self_attn.{kind}_norm") for kind in ("q", "k")]
        for profile, shifts in profiles.items():
            for tokens, counts in multiplicities.items():
                norm_remainders = norm_outputs = rope_remainders = joint_remainders = bound = output = 0
                for kind, weights, shift, heads in zip(("q", "k"), gains, shifts, head_counts, strict=True):
                    rotary = 4 + shift
                    joint = norm_bits + rotary
                    # Count against the previous exact range reductions,
                    # which use the conservative common signed 24-bit input bound.
                    signed_coordinate = ceil_root * ceildiv(32 * q, 31) + 256
                    norm_outputs += heads * tokens * sum(
                        digits(min(24, (ceildiv(signed_coordinate * abs(g), q) + 1).bit_length() + 1))
                        for g in weights)
                    norm_remainders += heads * tokens * sum(digits(reduced_shift(norm_bits, g)) for g in weights)
                    input_bound = projection[layer, f"{kind}_proj"]
                    normalized = ceil_root * ceildiv(32 * q, 31) + ceildiv(input_bound, 2 * reciprocal)
                    for i, combinations in enumerate(counts):
                        g0, g1 = weights[i], weights[i + width // 2]
                        for a, b, count in combinations:
                            rope_remainders += 2 * heads * count * digits(reduced_shift(rotary, a, b))
                            for u, v in ((a*g0, -b*g1), (b*g0, a*g1)):
                                if u or v:
                                    joint_remainders += heads * count * digits(reduced_shift(joint, u, v))
                                left = normalized * reciprocal * (abs(u) + abs(v)) + (1 << (joint - 1))
                                output = max(output, left >> joint)
                                right = (1 << (joint + 23)) + (1 << joint) - 1
                                bound = max(bound, left + right)
                rows.append(dict(layer=layer, tokens=tokens, profile=profile,
                                 norm_remainder=norm_remainders, norm_output_range=norm_outputs,
                                 rope_remainder=rope_remainders, joint_remainder=joint_remainders,
                                 saved=norm_remainders + norm_outputs + rope_remainders - joint_remainders,
                                 field_bound=bound, within_field_margin=bound < field_margin,
                                 fused_output_bound=output, inside_signed_24=output < 1 << 23))
    args.output.write_text(json.dumps(dict(checkpoint=args.checkpoint.name, field_margin=field_margin,
                                           results=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
