#!/usr/bin/env python3
"""Audit the output-projection range and scale changes for Qwen3-0.6B."""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

from qwen_shift_cost import ceildiv, digits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    assert config["model_type"] == "qwen3" and not config["attention_bias"]
    assert round(config["rms_norm_eps"] * 1024**2 * 4096) >= 65
    path = args.checkpoint / "model.safetensors"
    with path.open("rb") as stream:
        header_size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(header_size))

    def weight(name):
        entry = header[name + ".weight"]
        assert entry["dtype"] == "BF16"
        raw = np.memmap(path, mode="r", dtype="<u2", offset=8 + header_size + entry["data_offsets"][0],
                        shape=tuple(entry["shape"]))
        values = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return np.floor(values * 1024 + 0.5).astype(np.int64)

    q = 1024
    bits = 24
    hidden = config["hidden_size"]
    width = config["head_dim"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    intermediate = config["intermediate_size"]
    root = math.isqrt(hidden)
    ceil_root = root + (root * root != hidden)
    # Use the same conservative 2x norm bound as virtual projection certification.
    reciprocal_error = ceildiv(1 << (bits - 1), 2 << 14)
    norm = ceil_root * (2 * q + reciprocal_error)
    # The registered epsilon also gives the existing 31/32 lower bound
    # on the floored integer square root relative to the true RMS scale.
    tight_norm = ceil_root * (ceildiv(32 * q, 31) + reciprocal_error)
    bounds = []
    qk_bounds = []
    field_margin = ((1 << 64) - 59) // 8
    epsilon = round(config["rms_norm_eps"] * q*q * 4096)
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        gain = weight(prefix + "input_layernorm")
        v = weight(prefix + "self_attn.v_proj")
        scaled = v * gain
        assert int(np.abs(scaled).max())**2 * hidden < 1 << 63
        squares = np.sum(scaled * scaled, axis=1)
        row_l1 = np.abs(v).sum(axis=1)
        v_bound = []
        for square, l1 in zip(squares.tolist(), row_l1.tolist(), strict=True):
            root = math.isqrt(square)
            upper = root + (root * root != square)
            v_bound.append(ceildiv(2 * norm * upper + q * l1 + q*q, 2*q*q))
        # A normalized sum of nonnegative weights stays within the bound
        # of the corresponding V coordinate, including integer rounding.
        attention_limit = np.repeat(np.asarray(v_bound).reshape(kv_heads, width),
                                    heads // kv_heads, axis=0).reshape(-1)
        for kind in ("q_proj", "k_proj"):
            matrix = weight(prefix + "self_attn." + kind)
            scaled = matrix * gain
            assert int(np.abs(scaled).max())**2 * hidden < 1 << 63
            squares = np.sum(scaled * scaled, axis=1).tolist()
            l1 = np.abs(matrix).sum(axis=1).tolist()
            roots = [r + (r*r != n) for n, r in zip(squares, map(math.isqrt, squares), strict=True)]
            for fraction in (10, 12, 16, 20):
                divisor = 1 << (20 - fraction)
                bound = max((ceildiv(2 * tight_norm * a + q * b + divisor, 2 * q * divisor)
                             for a, b in zip(roots, l1, strict=True)))
                mean = 4096 * bound**2 + (epsilon << (2 * (fraction - 10)))
                qk_bounds.append(dict(layer=layer + 1, operator=kind, fraction=fraction,
                                      projection_shift=20-fraction, max_abs=bound,
                                      inside_signed_24=bound < 1 << (bits - 1),
                                      rms_radicand_bound=mean, within_field_margin=mean < field_margin))

        o = weight(prefix + "self_attn.o_proj")
        assert int(np.abs(o).max()) * int(attention_limit.max()) * o.shape[1] < 1 << 63
        dot_bound = int((np.abs(o) @ attention_limit).max())
        independent = (dot_bound + q // 2) // q

        # All V coordinates in a head use the same Attention weights. Bound
        # each O-weighted head as one weighted average of a composed form.
        per_output = np.zeros(o.shape[0], dtype=np.int64)
        for h in range(heads):
            kv = h // (heads // kv_heads)
            o_block = o[:, h * width:(h + 1) * width]
            v_block = v[kv * width:(kv + 1) * width]
            assert width * int(np.abs(o_block).max()) * int(np.abs(v_block).max()) < 1 << 53
            composed = np.abs((o_block.astype(np.float64) @ v_block.astype(np.float64)).astype(np.int64))
            assert int(composed.max()) * int(np.abs(gain).max()) < 1 << 62
            scaled_composed = composed * np.abs(gain)
            extra = max(0, int(scaled_composed.max()).bit_length() - 26)
            scaled_composed = (scaled_composed + (1 << extra) - 1) >> extra
            assert hidden * int(scaled_composed.max())**2 < 1 << 63
            squares = np.sum(scaled_composed * scaled_composed, axis=1).tolist()
            roots = np.array([r + (r*r != n) for n, r in zip(squares, map(math.isqrt, squares), strict=True)])
            assert tight_norm * (int(roots.max()) << extra) + q*q < 1 << 63
            linear = (tight_norm * (roots << extra) + q*q - 1) // (q*q)
            normalize_rounding = (composed.sum(axis=1) + 2*q - 1) // (2*q)
            value_and_attention_rounding = np.abs(o_block).sum(axis=1)
            per_output += linear + normalize_rounding + value_and_attention_rounding
        composed_bound = (int(per_output.max()) + q // 2) // q
        output = min(independent, composed_bound)
        bounds.append(dict(layer=layer + 1, max_v=max(v_bound), independent_bound=independent,
                           composed_bound=composed_bound, max_abs_o=output,
                           below_existing_range=output < 1 << (bits - 1)))

    ordinary = heads * width + 2 * kv_heads * width + 2 * hidden + intermediate
    per_token = dict(
        q8_projection_weights=ordinary * (digits(10) - digits(8)),
        q8_input_rmsnorm=(heads + 2 * kv_heads) * width * (digits(10) - digits(8))
                         - hidden * (digits(26) - digits(24)),
        q8_post_attention_rmsnorm=intermediate * (digits(10) - digits(8))
                                  - hidden * (digits(26) - digits(24)),
        fuse_o_residual=hidden * digits(bits),
        q12_qk_outputs=(heads + kv_heads) * width * (digits(10) - digits(8)),
    )
    args.output.write_text(json.dumps(dict(checkpoint=args.checkpoint.name, activation_bits=bits,
                                           bounds=bounds, qk_bounds=qk_bounds,
                                           rows_removed_per_token=per_token), indent=2) + "\n")


if __name__ == "__main__":
    main()
