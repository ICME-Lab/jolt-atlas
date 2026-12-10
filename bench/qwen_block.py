#!/usr/bin/env python3
"""CPU fixed-point witness generator for one Qwen3 transformer block.

Run with NumPy and MLX installed:
    python bench/qwen_block.py CHECKPOINT 151644 8948 198 2308 --trace witness.npz
"""

import argparse
from hashlib import sha256
import json
from math import isqrt, sqrt
from pathlib import Path

import numpy as np

Q = 1 << 10
EXP_LIMIT = 1 << 12
EXP_STEP = 256
SILU_LIMIT = 16 * Q
FP64_SIGNED_MAX = ((1 << 64) - 60) // 2
I32_RANGE = 1 << 31


def quantize(values, scale):
    return np.floor(np.asarray(values, dtype=np.float64) * scale + 0.5).astype(np.int64)


def magnitude(values):
    return max(abs(int(values.min())), abs(int(values.max()))) if values.size else 0


def check_bound(bound):
    if bound > FP64_SIGNED_MAX:
        raise ValueError("integer operation would exceed the signed fp64 witness interval")


def products(left, right):
    check_bound(magnitude(left) * magnitude(right))
    return left * right


def matmul(left, right):
    check_bound(magnitude(left) * magnitude(right) * left.shape[-1])
    return left @ right


class Witness:
    def __init__(self):
        self.columns = {}
        self.lookups = {}

    def put(self, name, values):
        if name in self.columns:
            raise ValueError(f"duplicate witness column {name}")
        self.columns[name] = values
        return values

    def lookup(self, name, address, table):
        if np.any(address < 0) or np.any(address >= len(table)):
            raise ValueError(f"invalid {name} lookup address")
        self.lookups[name] = len(table)
        self.put(name + ".address", address)
        return table[address]

    def bound(self, name, value, exclusive):
        if np.any(value < 0) or np.any(value >= exclusive):
            raise ValueError(f"invalid range witness for {name}")
        bits = max(1, (exclusive - 1).bit_length())
        # Four-bit digits are lookup addresses. The final digit can have a smaller range.
        for j in range(0, bits, 4):
            width = min(4, bits - j)
            self.lookup(f"{name}.digit{j // 4}", (value >> j) & ((1 << width) - 1),
                        np.arange(1 << width, dtype=np.int64))
        return self.put(name, value)

    def divide(self, name, numerator, denominator, *, denominator_bound=None):
        if np.any(denominator <= 0):
            raise ValueError(f"nonpositive denominator for {name}")
        if denominator_bound is None:
            check_bound(magnitude(numerator) + magnitude(denominator))
            adjusted = numerator + denominator // 2
            modulus = denominator
            remainder_bound = int(denominator)
        else:
            if np.any(denominator > denominator_bound):
                raise ValueError(f"denominator bound exceeded for {name}")
            check_bound(2 * magnitude(numerator) + magnitude(denominator))
            adjusted = 2 * numerator + denominator
            modulus = 2 * denominator
            remainder_bound = 2 * denominator_bound
        output, remainder = np.divmod(adjusted, modulus)
        if np.any(output < -I32_RANGE) or np.any(output >= I32_RANGE):
            raise ValueError(f"Q10 output exceeds signed 32 bits for {name}")
        self.bound(name + ".remainder", remainder, remainder_bound)
        if denominator_bound is not None:
            self.bound(name + ".remainder_slack", modulus - 1 - remainder, remainder_bound)
        return self.put(name + ".output", output)

    def q10(self, name, numerator):
        return self.divide(name, numerator, np.array(Q))


def normalize(w, name, source, gain, eps):
    width = source.shape[-1]
    check_bound(magnitude(source) ** 2 * width * 4096 + eps * width)
    squares = (source * source).sum(axis=-1, keepdims=True) * 4096
    mean, rem = np.divmod(squares, width)
    w.bound(name + ".mean_remainder", rem, width)
    radicand = w.put(name + ".radicand", mean + eps)
    root = w.put(name + ".root", np.fromiter(
        (isqrt(int(n)) for n in radicand.flat), dtype=np.int64,
        count=radicand.size).reshape(radicand.shape))
    check_bound((magnitude(root) + 1) ** 2)
    lower = radicand - root * root
    upper = 2 * root - lower
    root_bound = isqrt(I32_RANGE ** 2 * 4096 + eps)
    square_slack_bound = 2 * root_bound + 1
    w.bound(name + ".sqrt_lower", lower, square_slack_bound)
    w.bound(name + ".sqrt_upper", upper, square_slack_bound)
    normal = w.divide(name + ".division", products(source, np.array(Q * 64)), root,
                        denominator_bound=root_bound)
    return w.q10(name + ".gain", products(normal, gain))


def rotary(w, name, value, cos, sin):
    check_bound(2 * magnitude(value) * max(magnitude(cos), magnitude(sin)))
    left, right = np.split(value, 2, axis=-1)
    rotated = np.concatenate((left * cos - right * sin, right * cos + left * sin), axis=-1)
    return w.q10(name, rotated)


def attention(w, q, k, v, exp, fraction):
    tokens, heads, width = q.shape
    sharing = heads // k.shape[1]
    cells = np.tril_indices(tokens)
    upper = (1 << 24) * Q * Q
    scores, maxima, winners, gaps, addresses, excesses, den, num = ([] for _ in range(8))
    for head in range(heads):
        group = head // sharing
        score = matmul(q[:, head], k[:, group].T)
        masked = np.where(np.arange(tokens) <= np.arange(tokens)[:, None], score,
                          np.iinfo(np.int64).min)
        best = masked.argmax(axis=-1)
        maximum = score[np.arange(tokens), best]
        check_bound(2 * magnitude(score) * fraction)
        gap = maximum[cells[0]] - score[cells]
        raw, rem = np.divmod(gap * fraction, upper)
        address = np.minimum(raw, len(exp) - 1)
        weights = np.zeros((tokens, tokens), dtype=np.int64)
        weights[cells] = exp[address]
        scores.append(score[cells])
        maxima.append(maximum)
        winners.append(best)
        gaps.append((gap, rem))
        addresses.append(address)
        excesses.append(raw - address)
        den.append(weights.sum(axis=-1, keepdims=True))
        num.append(matmul(weights, v[:, group]))
    winner = np.stack(winners)
    w.put("attention.score", np.stack(scores))
    w.put("attention.max", np.stack(maxima))
    w.bound("attention.max_index", winner, tokens)
    w.bound("attention.max_causal_slack", np.arange(tokens) - winner, tokens)
    gap, remainder = (np.stack(column) for column in zip(*gaps))
    w.bound("attention.nonnegative_gap", gap, 1 << 63)
    w.bound("attention.exp_address_remainder", remainder, upper)
    address = np.stack(addresses)
    w.lookup("attention.exp", address, exp)
    excess = np.stack(excesses)
    w.bound("attention.exp_clip_excess", excess, 1 << 31)
    if np.any((len(exp) - 1 - address) * (excess != 0)):
        raise ValueError("invalid attention exponent clipping")
    denominator = w.put("attention.denominator", np.stack(den, axis=1))
    numerator = w.put("attention.numerator", np.stack(num, axis=1))
    return w.divide("attention.rounded_division", numerator, denominator,
                    denominator_bound=tokens * (1 << 12)).reshape(tokens, -1)


def silu(w, gate, table):
    clipped = np.clip(gate, -SILU_LIMIT, SILU_LIMIT)
    value = w.lookup("mlp.silu", clipped + SILU_LIMIT, table)
    lower = np.maximum(clipped - gate, 0)
    upper = np.maximum(gate - clipped, 0)
    w.bound("mlp.silu_lower_excess", lower, I32_RANGE)
    w.bound("mlp.silu_upper_excess", upper, I32_RANGE)
    if np.any((clipped + SILU_LIMIT) * (lower != 0)) or np.any(
            (SILU_LIMIT - clipped) * (upper != 0)):
        raise ValueError("invalid SiLU clipping")
    return w.put("mlp.silu.output", value + upper)


def block(cfg, weights, source, positions):
    heads, groups, width = (cfg[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    if (heads % groups or width % 2 or np.any(positions < 0)
            or source.shape != (len(positions), cfg["hidden_size"]) or not len(positions)):
        raise ValueError("invalid head layout or positions")
    w = Witness()
    w.put("hidden.input", source)
    eps = max(1, round(cfg["rms_norm_eps"] * Q * Q * 4096))
    frequency = cfg["rope_theta"] ** (-np.arange(0, width, 2) / width)
    angles = positions[:, None, None] * frequency
    cos = quantize(np.cos(angles), Q)
    sin = quantize(np.sin(angles), Q)
    exp = quantize(np.exp(-np.arange(EXP_LIMIT) / EXP_STEP), 1 << 12)
    keys = np.arange(-SILU_LIMIT, SILU_LIMIT + 1) / Q
    silu_table = quantize(keys / (1 + np.exp(-keys)), Q)
    silu_table[0] = 0
    silu_table[-1] = SILU_LIMIT

    def norm(name, values):
        return normalize(w, name, values, weights[name], eps)

    def linear(name, values):
        return w.q10(name, matmul(values, weights[name].T))

    def residual(name, skip, branch):
        check_bound(magnitude(skip) + magnitude(branch))
        value = skip + branch
        if np.any(value < -I32_RANGE) or np.any(value >= I32_RANGE):
            raise ValueError(f"residual exceeds signed 32 bits for {name}")
        return w.put(name, value)

    y = norm("input_layernorm", source)
    q = linear("self_attn.q_proj", y).reshape(len(positions), heads, width)
    k = linear("self_attn.k_proj", y).reshape(len(positions), groups, width)
    v = linear("self_attn.v_proj", y).reshape(len(positions), groups, width)
    q = rotary(w, "rope.q", norm("self_attn.q_norm", q), cos, sin)
    k = rotary(w, "rope.k", norm("self_attn.k_norm", k), cos, sin)
    fraction = round((1 << 24) * EXP_STEP / sqrt(width))
    y = attention(w, q, k, v, exp, fraction)
    skip = residual("attention.residual", source, linear("self_attn.o_proj", y))
    y = norm("post_attention_layernorm", skip)
    gate = silu(w, linear("mlp.gate_proj", y), silu_table)
    gated = w.q10("mlp.gated", products(gate, linear("mlp.up_proj", y)))
    output = residual("hidden.output", skip, linear("mlp.down_proj", gated))
    return output, w, {"rope.cos": cos, "rope.sin": sin, "attention.exp": exp,
                       "mlp.silu": silu_table}


def load(checkpoint, layer, tokens):
    # MLX decodes the checkpoint's BF16 values. All block arithmetic uses NumPy on CPU.
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    cfg = json.loads((checkpoint / "config.json").read_text())
    if (cfg["model_type"] != "qwen3" or cfg["attention_bias"] or cfg.get("rope_scaling")
            or cfg.get("use_sliding_window") or not 0 <= layer < cfg["num_hidden_layers"]
            or len(tokens) > cfg["max_position_embeddings"]
            or any(not 0 <= t < cfg["vocab_size"] for t in tokens)):
        raise ValueError("unsupported checkpoint, layer, or token sequence")
    path = checkpoint / "model.safetensors"
    all_weights = mx.load(str(path))
    prefix = f"model.layers.{layer}."
    weights = {key[len(prefix):-len(".weight")]: quantize(np.asarray(value.astype(mx.float32)), Q)
               for key, value in all_weights.items()
               if key.startswith(prefix) and key.endswith(".weight")}
    source = quantize(np.asarray(
        all_weights["model.embed_tokens.weight"][mx.array(tokens)].astype(mx.float32)), Q)
    return cfg, weights, source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("token", type=int, nargs="+")
    p.add_argument("--trace", type=Path, help="write block witnesses and model weights as a NumPy archive")
    args = p.parse_args()
    cfg, weights, source = load(args.checkpoint, 0, args.token)
    output, witness, public = block(cfg, weights, source, np.arange(len(args.token)))
    weights = {"weight." + name: value for name, value in weights.items()}
    if args.trace:
        np.savez(args.trace, **witness.columns, **weights,
                 **{"public." + name: value for name, value in public.items()})
    result = {
        "tokens": len(args.token),
        "lookup_columns": len(witness.lookups),
        "output_sha256": sha256(output.astype("<i8").tobytes()).hexdigest(),
        "output_shape": output.shape,
        "weights": {name: value.shape for name, value in weights.items()},
        "lookups": {name: {"shape": witness.columns[name + ".address"].shape, "table": size}
                    for name, size in witness.lookups.items()},
        "rope_remainder_sites": (witness.columns["rope.q.remainder"].size
                                 + witness.columns["rope.k.remainder"].size),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
