#!/usr/bin/env python3
"""Count Shout digits and bound deferred products for compact Q10 Qwen3."""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np


def ceildiv(a, b):
    return (a + b - 1) // b


def digits(bits):
    return ceildiv(bits, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("gated_bounds", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    assert config["model_type"] == "qwen3" and not config["attention_bias"]
    assert round(config["rms_norm_eps"] * 1024**2 * 4096) >= 65
    path = args.checkpoint / "model.safetensors"
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))

    def weight(name):
        entry = header[name + ".weight"]
        assert entry["dtype"] == "BF16"
        source = np.memmap(path, mode="r", dtype="<u2", offset=8 + size + entry["data_offsets"][0],
                           shape=tuple(entry["shape"]))
        values = (source.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return np.floor(values * 1024 + 0.5).astype(np.int64)

    checkpoint_bounds = {record["layer"]: record for record in json.loads(args.gated_bounds.read_text())
                         if (record["norm"], record["gate"]) == (14, 4)}
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    width = config["head_dim"]
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    tokens = (128, 1024, 2048, 4096)
    candidates = ((0, 4), (2, 2), (4, 0), (2, 6), (4, 4), (6, 2),
                  (4, 8), (6, 6), (8, 4), (8, 8))
    profiles = {}
    for context in tokens:
        angles = np.arange(context)[:, None] * config["rope_theta"] ** (-np.arange(0, width, 2) / width)
        co, si = (np.floor(16 * fn(angles) + 0.5).astype(np.int64) for fn in (np.cos, np.sin))
        max_square = int(np.max(co * co + si * si))
        root = math.isqrt(max_square)
        profiles[context] = root + (root * root != max_square)

    attention = []
    mlp = []
    # This is the existing 24-bit fixture's compact Q14 RMSNorm bound.
    normalized = ceildiv(32 * 1024, 31) + 1 + ceildiv(1 << 23, 2 << 14)
    field_margin = ((1 << 64) - 59) // 8
    for layer in range(1, config["num_hidden_layers"] + 1):
        prefix = f"model.layers.{layer - 1}."
        normalized_gain = []
        for kind in ("q_norm", "k_norm"):
            gain = weight(prefix + "self_attn." + kind)
            magnitude = max(-int(gain.min()) - 1, int(gain.max()))
            normalized_gain.append(ceildiv(normalized * (1 << magnitude.bit_length()), 1024) + 1)
        for context, rotation in profiles.items():
            def gap_bits(q, k):
                q_bound, k_bound = (ceildiv(norm * rotation, 16 << shift) + 1
                                    for norm, shift in zip(normalized_gain, (q, k), strict=True))
                return (2 * width * q_bound * k_bound).bit_length()

            old_shift = 20
            old_high = max(2, digits(gap_bits(0, 0) - old_shift))
            pairs = heads * context * (context + 1) // 2
            for q, k in candidates:
                shift = old_shift - q - k
                high = max(2, digits(gap_bits(q, k) - shift))
                # Retain the old signed output width in RoPE. Only count the
                # increase to its existing remainder, with no new rounding.
                added = context * width * (heads * (digits(4 + q) - 1) + kv_heads * (digits(4 + k) - 1))
                saved = pairs * (digits(old_shift) + old_high - digits(shift) - high)
                attention.append(dict(layer=layer, tokens=context, q=q, k=k,
                                      causal_pairs=pairs, previous_high_digits=old_high, high_digits=high,
                                      score_gap_rows_removed=saved, rope_rows_added=added,
                                      net_rows_removed=saved - added))
        down = weight(prefix + "mlp.down_proj")
        max_row_l1 = int(np.abs(down).sum(axis=1).max())
        gated = checkpoint_bounds[layer]
        # U is the exact up projection. If u=round(U/1024) and
        # g=round(a*u/16), then |a*U - 16384*g| <= 8192 + 512*|a|.
        wide_gated = (gated["bound"] << 14) + 8192 + (512 << 13)
        # Include the two signed residual terms scaled by the new divisor.
        relation = max_row_l1 * wide_gated + (1 << 48) + (1 << 25)
        mlp.append(dict(layer=layer, down_max_row_l1=max_row_l1,
                        exact_gated_bound=wide_gated, down_relation_bound=relation,
                        within_current_field_margin=relation < field_margin,
                        only_move_up_rows_removed_per_token=intermediate * (digits(10) + digits(4) - digits(14)),
                        move_up_and_gate_product_rows_removed_per_token=(
                            intermediate * (digits(10) + digits(4) + digits(gated["signed_bits"]))
                            - hidden * (digits(24) - digits(10)))))
    result = dict(checkpoint=args.checkpoint.name, activation_bits=24, field_margin=field_margin,
                  gated_bounds=args.gated_bounds.name, attention=attention, mlp=mlp)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
