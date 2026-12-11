#!/usr/bin/env python3
"""Export Q10 parameters and token embeddings for Qwen3 proofs."""

import argparse
import json
from math import log2, sqrt
from pathlib import Path
import struct
import sys
from contextlib import nullcontext

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tokens", type=int, nargs="+")
    parser.add_argument("--layers", type=int, default=1, help="export this many consecutive layers from layer zero")
    parser.add_argument("--activation-bits", type=int, choices=range(12, 25), default=24)
    parser.add_argument("--compact-nonlinear", action="store_true")
    parser.add_argument("--separate-exponent-address", action="store_true",
                        help="keep the redundant address in the compact comparison profile")
    parser.add_argument("--gated-bounds", type=Path, help="layer bounds for compact Q14 norm and Q4 gate")
    parser.add_argument("--mlp-q8", action="store_true",
                        help="keep the exact up dot, round the gated product to Q8")
    parser.add_argument("--attention-windows", type=Path,
                        help="use the calibrated layer windows from the profile comparison JSON")
    args = parser.parse_args()
    if args.mlp_q8 and (not args.compact_nonlinear or args.separate_exponent_address or not args.gated_bounds):
        parser.error("--mlp-q8 requires compact quotient reuse and checkpoint gated bounds")
    if args.attention_windows and (not args.compact_nonlinear or args.separate_exponent_address or args.mlp_q8):
        parser.error("--attention-windows requires compact quotient reuse and the standard MLP")
    if (args.gated_bounds or args.separate_exponent_address) and not args.compact_nonlinear:
        parser.error("--gated-bounds and --separate-exponent-address require --compact-nonlinear")
    gated_bits = {}
    if args.gated_bounds:
        for row in json.loads(args.gated_bounds.read_text()):
            if (row["norm"], row["gate"]) == (14, 4):
                bits = row["signed_bits"]
                if args.mlp_q8:
                    # Moving the up and gated rounds adds at most 8192 plus half
                    # an up-projection rounding unit times the Q4 SiLU bound.
                    wide = (row["bound"] << 14) + 8192 + (512 << 13)
                    bits = ((wide + (1 << 15)) >> 16).bit_length() + 1
                gated_bits[row["layer"] - 1] = bits
        if any(layer not in gated_bits for layer in range(args.layers)):
            parser.error("missing Q14 norm / Q4 gate bounds for requested layers")
    config = json.loads((args.checkpoint / "config.json").read_text())
    windows = None
    if args.attention_windows:
        profile = json.loads(args.attention_windows.read_text())
        if profile["checkpoint"] != args.checkpoint.name:
            parser.error("the attention windows were calibrated for a different checkpoint")
        windows = profile["screen"]["mixed_windows"]["head_windows"]
        if len(windows) < args.layers or any(len(row) != config["num_attention_heads"]
                                             for row in windows[:args.layers]):
            parser.error("missing attention windows for the requested checkpoint layers")
    if (config["model_type"] != "qwen3" or config["attention_bias"]
            or config.get("rope_scaling") or config.get("use_sliding_window")):
        parser.error("expected a bias-free Qwen3 model with full attention")
    if not 1 <= args.layers <= config["num_hidden_layers"]:
        parser.error("invalid layer count")
    weights_path = args.checkpoint / "model.safetensors"
    with weights_path.open("rb") as stream:
        header_len, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(header_len))
    if any(i < 0 or i >= config["vocab_size"] for i in args.tokens):
        parser.error("token ID outside the vocabulary")

    def tensor(name):
        entry = header[name]
        if entry["dtype"] != "BF16":
            raise ValueError(f"expected BF16 for {name}")
        return np.memmap(weights_path, dtype="<u2", mode="r",
                         offset=8 + header_len + entry["data_offsets"][0], shape=tuple(entry["shape"]))

    def q10(bits):
        values = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return np.floor(1024 * values + 0.5).astype("<i8")

    tokens = len(args.tokens)
    head = config["head_dim"]
    theta = config["rope_theta"]
    angle = np.arange(tokens)[:, None] * theta ** (-np.arange(0, head, 2) / head)
    scale = 16 if args.compact_nonlinear else 1024
    cos = np.floor(scale * np.cos(angle) + 0.5).astype("<i8")
    sin = np.floor(scale * np.sin(angle) + 0.5).astype("<i8")
    # Keep the old target spacing of 1/256 in real logits, with a public
    # power-of-two shift for the Q10 Q/K dot product.
    logit_scale = 1024**2 * sqrt(head)
    shift = max(0, round(log2(logit_scale / 256)))
    if args.compact_nonlinear:
        shift += 4
    exp_scale = 128 if args.compact_nonlinear else 4096
    exp = np.floor(exp_scale * np.exp(-np.arange(4096) * (2**shift / logit_scale)) + 0.5).astype("<i8")
    if args.compact_nonlinear:
        exp = np.minimum(exp, 127)
    limit = 16 * scale
    keys = np.arange(-limit, limit + 1)
    silu = np.floor(keys / (1 + np.exp(-keys / scale)) + 0.5).astype("<i8")
    silu[0], silu[-1] = 0, limit
    tensor_names = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm",
        "self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm",
    ]
    def signed_bits(arrays):
        magnitude = max(max(-int(a.min()) - 1, int(a.max())) for a in arrays)
        return max(2, magnitude.bit_length() + 1)

    embeddings = q10(tensor("model.embed_tokens.weight")[args.tokens])
    magic = b"QWEN3S11"
    if args.compact_nonlinear:
        magic = b"QWEN3S12" if args.separate_exponent_address else b"QWEN3S13"
    if args.mlp_q8:
        magic = b"QWEN3S14"
    if windows is not None:
        magic = b"QWEN3S15"
    sink = nullcontext(sys.stdout.buffer) if str(args.output) == "-" else args.output.open("wb")
    with sink as stream:
        for layer in range(args.layers):
            parameters = [q10(tensor(f"model.layers.{layer}.{name}.weight")) for name in tensor_names]
            weight_bits = signed_bits(parameters)
            qk_gain_bits = [signed_bits([gain]) for gain in parameters[8:10]]
            stream.write(magic)
            stream.write(struct.pack("<12q", tokens, config["hidden_size"], config["num_attention_heads"],
                                     config["num_key_value_heads"], head, config["intermediate_size"],
                                     args.activation_bits, weight_bits, round(config["rms_norm_eps"] * 1024**2 * 4096),
                                     shift, *qk_gain_bits))
            if args.compact_nonlinear:
                stream.write(struct.pack("<q", gated_bits.get(layer, 30)))
            if windows is not None:
                stream.write(struct.pack(f"<{len(windows[layer])}q", *windows[layer]))
            stream.write(cos.tobytes())
            stream.write(sin.tobytes())
            stream.write(exp.tobytes())
            stream.write(silu.tobytes())
            if layer == 0:
                stream.write(embeddings.tobytes())
            for values in parameters:
                stream.write(memoryview(values).cast("B"))


if __name__ == "__main__":
    main()
