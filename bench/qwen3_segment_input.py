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
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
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
    cos = np.floor(1024 * np.cos(angle) + 0.5).astype("<i8")
    sin = np.floor(1024 * np.sin(angle) + 0.5).astype("<i8")
    # Keep the old target spacing of 1/256 in real logits, with a public
    # power-of-two shift for the Q10 Q/K dot product.
    logit_scale = 1024**2 * sqrt(head)
    shift = max(0, round(log2(logit_scale / 256)))
    exp = np.floor(4096 * np.exp(-np.arange(4096) * (2**shift / logit_scale)) + 0.5).astype("<i8")
    keys = np.arange(-16384, 16385)
    silu = np.floor(keys / (1 + np.exp(-keys / 1024)) + 0.5).astype("<i8")
    silu[0], silu[-1] = 0, 16384
    tensor_names = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm",
        "self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm",
    ]
    def signed_bits(arrays):
        magnitude = max(max(-int(a.min()) - 1, int(a.max())) for a in arrays)
        return max(2, magnitude.bit_length() + 1)

    embeddings = q10(tensor("model.embed_tokens.weight")[args.tokens])
    sink = nullcontext(sys.stdout.buffer) if str(args.output) == "-" else args.output.open("wb")
    with sink as stream:
        for layer in range(args.layers):
            parameters = [q10(tensor(f"model.layers.{layer}.{name}.weight")) for name in tensor_names]
            weight_bits = signed_bits(parameters)
            qk_gain_bits = [signed_bits([gain]) for gain in parameters[8:10]]
            stream.write(b"QWEN3S11")
            stream.write(struct.pack("<12q", tokens, config["hidden_size"], config["num_attention_heads"],
                                     config["num_key_value_heads"], head, config["intermediate_size"],
                                     args.activation_bits, weight_bits, round(config["rms_norm_eps"] * 1024**2 * 4096),
                                     shift, *qk_gain_bits))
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
