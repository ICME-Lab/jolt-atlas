#!/usr/bin/env python3
"""CPU fixed-point witness generator for one Qwen3 transformer block.

Run with NumPy and MLX installed:
    python bench/qwen_block.py CHECKPOINT 151644 8948 198 2308 --trace witness.npz
"""

import argparse
from hashlib import sha256
import json
import struct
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
    def __init__(self, relations=None):
        self.relations = relations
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
        if self.relations is not None:
            self.relations.lookup(name, address, table)
        return table[address]

    def equation(self, name, *summands, summed=0):
        if self.relations is not None:
            coefficients = [c for c, *_ in summands]
            terms = [(a, b[0] if b else np.int64(1)) for _, a, *b in summands]
            self.relations.row(name, coefficients, terms, summed)

    def dot(self, name, a, b):
        out = matmul(a, b)
        if self.relations is not None:
            mask = (np.arange(a.shape[-1]) == 0).astype(np.int64)
            self.equation(name, (1, a[..., :, None, :], b.T), (-1, out[..., None], mask), summed=1)
        return out

    def mul(self, name, a, b):
        out = products(a, b)
        self.equation(name, (1, a, b), (-1, out))
        return out

    def bound(self, name, value, exclusive):
        if np.any(value < 0) or np.any(value >= exclusive):
            raise ValueError(f"invalid range witness for {name}")
        bits = max(1, (exclusive - 1).bit_length())
        self.digits(name, value, bits)
        if exclusive & (exclusive - 1):
            slack = exclusive - 1 - value
            self.digits(name + ".limit_slack", slack, bits)
            self.equation(name + ".limit", (1, value), (1, slack), (1 - exclusive, np.int64(1)))
            self.put(name + ".limit_slack", slack)
        return self.put(name, value)

    def digits(self, name, value, bits):
        # Four-bit digits are lookup addresses. The final digit can have a smaller range.
        reads = []
        for j in range(0, bits, 4):
            width = min(4, bits - j)
            read = self.lookup(f"{name}.digit{j // 4}", (value >> j) & ((1 << width) - 1),
                               np.arange(1 << width, dtype=np.int64))
            reads.append((1 << j, read))
        self.equation(name + ".reconstruct", (-1, value), *reads)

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
            slack = self.bound(name + ".remainder_slack", modulus - 1 - remainder, remainder_bound)
            positive = self.bound(name + ".denominator_positive", denominator - 1, denominator_bound)
            self.equation(name + ".positive", (1, positive), (-1, denominator), (1, np.int64(1)))
            self.equation(name + ".slack", (1, slack), (1, remainder), (-2, denominator), (1, np.int64(1)))
            self.equation(name + ".divide", (2, numerator), (1, denominator),
                          (-2, denominator, output), (-1, remainder))
        else:
            self.equation(name + ".shift", (1, numerator), (Q // 2, np.int64(1)),
                          (-Q, output), (-1, remainder))
        return self.put(name + ".output", output)

    def q10(self, name, numerator):
        return self.divide(name, numerator, np.array(Q))

    def q10_chain(self, name, numerator, *summands, summed=0):
        output = self.q10(name, numerator)
        self.equation(name + ".source_chain", *summands, summed=summed)
        return output


def normalize(w, name, source, gain, eps):
    width = source.shape[-1]
    check_bound(magnitude(source) ** 2 * width * 4096 + eps * width)
    squares = (source * source).sum(axis=-1, keepdims=True) * 4096
    mean, rem = np.divmod(squares, width)
    w.bound(name + ".mean_remainder", rem, width)
    first = np.arange(width) == 0
    w.equation(name + ".mean", (4096, source, source), (-width, mean, first),
               (-1, rem, first), summed=1)
    radicand = w.put(name + ".radicand", mean + eps)
    w.equation(name + ".epsilon", (1, radicand), (-1, mean), (-eps, np.int64(1)))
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
    w.equation(name + ".sqrt_lower", (1, radicand), (-1, root, root), (-1, lower))
    w.equation(name + ".sqrt_upper", (2, root), (-1, lower), (-1, upper))
    numerator = w.mul(name + ".scale", source, np.int64(Q * 64))
    normal = w.divide(name + ".division", numerator, root,
                        denominator_bound=root_bound)
    return w.q10_chain(name + ".gain", products(normal, gain), (1, normal, gain))


def rotary(w, name, value, cos, sin):
    check_bound(2 * magnitude(value) * max(magnitude(cos), magnitude(sin)))
    left, right = np.split(value, 2, axis=-1)
    rotated = np.concatenate((left * cos - right * sin, right * cos + left * sin), axis=-1)
    return w.q10_chain(name, rotated,
                       (1, value, np.concatenate((cos, cos), axis=-1)),
                       (1, np.concatenate((right, left), axis=-1),
                        np.concatenate((-sin, sin), axis=-1)))


def attention(w, q, k, v, exp, fraction):
    tokens, heads, width = q.shape
    sharing = heads // k.shape[1]
    cells = np.tril_indices(tokens)
    upper = (1 << 24) * Q * Q
    scale_limit = 1 << 62
    gap_limit = (scale_limit - 1) // fraction + 1
    raw_limit = scale_limit // upper
    scores, full_scores, maxima, winners, selectors, gaps, addresses, excesses, den, num, read_values, heads_weights = (
        [] for _ in range(12))
    for head in range(heads):
        group = head // sharing
        score = w.dot(f"attention.{head}.qk", q[:, head], k[:, group].T)
        masked = np.where(np.arange(tokens) <= np.arange(tokens)[:, None], score,
                          np.iinfo(np.int64).min)
        best = masked.argmax(axis=-1)
        maximum = score[np.arange(tokens), best]
        w.bound(f"attention.{head}.score_range", score + (1 << 46), 1 << 47)
        check_bound(2 * magnitude(score) * fraction)
        gap = maximum[cells[0]] - score[cells]
        raw, rem = np.divmod(gap * fraction, upper)
        address = np.minimum(raw, len(exp) - 1)
        prefix = f"attention.{head}"
        selector = (best[:, None] == np.arange(tokens)).astype(np.int64)
        w.equation(prefix + ".max_select", (1, selector, score),
                   (-1, maximum[:, None], np.arange(tokens) == 0), summed=1)
        w.equation(prefix + ".max_address", (1, selector, np.arange(tokens)),
                   (-1, best[:, None], np.arange(tokens) == 0), summed=1)
        w.equation(prefix + ".max_unit", (1, selector), (-1, np.arange(tokens) == 0), summed=1)
        w.equation(prefix + ".max_bit", (1, selector, selector), (-1, selector))
        w.equation(prefix + ".gap", (1, maximum[cells[0]]), (-1, score[cells]), (-1, gap))
        w.equation(prefix + ".exp_scale", (fraction, gap), (-upper, raw), (-1, rem))
        w.equation(prefix + ".exp_clip", (1, raw), (-1, address), (-1, raw - address))
        w.equation(prefix + ".exp_endpoint", (1, len(exp) - 1 - address, raw - address))
        weights = np.zeros((tokens, tokens), dtype=np.int64)
        weights[cells] = exp[address]
        w.equation(prefix + ".causal_zero", (1, weights,
                   np.arange(tokens) > np.arange(tokens)[:, None]))
        read_values.append(weights[cells])
        full_scores.append(score)
        selectors.append(selector)
        scores.append(score[cells])
        maxima.append(maximum)
        winners.append(best)
        gaps.append((gap, rem))
        addresses.append(address)
        excesses.append(raw - address)
        total = weights.sum(axis=-1, keepdims=True)
        w.equation(prefix + ".denominator", (1, weights),
                   (-1, total, np.arange(tokens) == 0), summed=1)
        den.append(total)
        num.append(matmul(weights, v[:, group]))
        heads_weights.append(weights)
    winner = np.stack(winners)
    w.put("attention.score", np.stack(scores))
    w.put("attention.max", np.stack(maxima))
    w.put("attention.full_scores", np.stack(full_scores))
    w.put("attention.selector", np.stack(selectors))
    w.put("attention.weights", np.stack(heads_weights))
    w.bound("attention.max_index", winner, tokens)
    causal_slack = w.bound("attention.max_causal_slack", np.arange(tokens) - winner, tokens)
    w.equation("attention.max_causal_address", (1, winner), (1, causal_slack), (-1, np.arange(tokens)))
    gap, remainder = (np.stack(column) for column in zip(*gaps))
    w.bound("attention.nonnegative_gap", gap, gap_limit)
    address_unclipped, _ = np.divmod(gap * fraction, upper)
    w.bound("attention.exp_raw_address", address_unclipped, raw_limit)
    w.bound("attention.exp_address_remainder", remainder, upper)
    address = np.stack(addresses)
    exp_outputs = w.lookup("attention.exp", address, exp)
    w.equation("attention.exp_lookup_tie", (1, exp_outputs), (-1, np.stack(read_values)))
    excess = np.stack(excesses)
    w.bound("attention.exp_clip_excess", excess, 1 << 31)
    if np.any((len(exp) - 1 - address) * (excess != 0)):
        raise ValueError("invalid attention exponent clipping")
    denominator = w.put("attention.denominator", np.stack(den, axis=1))
    numerator = w.put("attention.numerator", np.stack(num, axis=1))
    output = w.divide("attention.rounded_division", numerator, denominator,
                      denominator_bound=tokens * (1 << 12))
    if w.relations is not None:
        # The quotient proof produces the evaluation at (token, head, channel).
        # This contraction consumes that claim directly and sums over key positions.
        reads = np.stack(heads_weights, axis=1)[:, :, None, :]
        value = v[:, np.arange(heads) // sharing, :].transpose(1, 2, 0)
        w.equation("attention.weighted_sum_chain", (1, reads, value), summed=1)
    return output.reshape(tokens, -1)


def silu(w, gate, table):
    clipped = np.clip(gate, -SILU_LIMIT, SILU_LIMIT)
    address = clipped + SILU_LIMIT
    value = w.lookup("mlp.silu", address, table)
    w.equation("mlp.silu_address", (1, address), (-1, clipped), (-SILU_LIMIT, np.int64(1)))
    lower = np.maximum(clipped - gate, 0)
    upper = np.maximum(gate - clipped, 0)
    w.bound("mlp.silu_lower_excess", lower, I32_RANGE)
    w.bound("mlp.silu_upper_excess", upper, I32_RANGE)
    if np.any((clipped + SILU_LIMIT) * (lower != 0)) or np.any(
            (SILU_LIMIT - clipped) * (upper != 0)):
        raise ValueError("invalid SiLU clipping")
    w.equation("mlp.silu.clip", (1, gate), (-1, clipped), (1, lower), (-1, upper))
    w.equation("mlp.silu.lower_endpoint", (1, clipped + SILU_LIMIT, lower))
    w.equation("mlp.silu.upper_endpoint", (1, SILU_LIMIT - clipped, upper))
    output = value + upper
    w.equation("mlp.silu.tail", (1, value), (1, upper), (-1, output))
    return w.put("mlp.silu.output", output)


def rotary_tables(cfg, positions):
    width = cfg["head_dim"]
    frequency = cfg["rope_theta"] ** (-np.arange(0, width, 2) / width)
    angles = positions[:, None, None] * frequency
    return quantize(np.cos(angles), Q), quantize(np.sin(angles), Q)


def shape_of(cfg, tokens):
    return (tokens, cfg["num_attention_heads"], cfg["num_key_value_heads"],
            cfg["head_dim"], cfg["hidden_size"])


def statement_weights(cfg):
    _, heads, groups, width, hidden = shape_of(cfg, 1)
    inner = cfg["intermediate_size"]
    shapes = {
        "self_attn.q_proj": (heads * width, hidden),
        "self_attn.k_proj": (groups * width, hidden),
        "self_attn.v_proj": (groups * width, hidden),
        "self_attn.o_proj": (hidden, heads * width),
        "self_attn.q_norm": (width,),
        "self_attn.k_norm": (width,),
        "input_layernorm": (hidden,),
        "post_attention_layernorm": (hidden,),
        "mlp.gate_proj": (inner, hidden),
        "mlp.up_proj": (inner, hidden),
        "mlp.down_proj": (hidden, inner),
    }
    return {name: np.zeros(shape, dtype=np.int64) for name, shape in shapes.items()}


def block(cfg, weights, source, positions, relations=None):
    heads, groups, width = (cfg[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    if (heads % groups or width % 2 or np.any(positions < 0)
            or source.shape != (len(positions), cfg["hidden_size"]) or not len(positions)):
        raise ValueError("invalid head layout or positions")
    w = Witness(relations)
    w.put("hidden.input", source)
    eps = max(1, round(cfg["rms_norm_eps"] * Q * Q * 4096))
    cos, sin = rotary_tables(cfg, positions)
    exp = quantize(np.exp(-np.arange(EXP_LIMIT) / EXP_STEP), 1 << 12)
    keys = np.arange(-SILU_LIMIT, SILU_LIMIT + 1) / Q
    silu_table = quantize(keys / (1 + np.exp(-keys)), Q)
    silu_table[0] = 0
    silu_table[-1] = SILU_LIMIT

    def norm(name, values):
        return normalize(w, name, values, weights[name], eps)

    def linear(name, values):
        matrix = weights[name]
        return w.q10_chain(name, matmul(values, matrix.T), (1, values[:, None, :], matrix),
                           summed=1)

    def residual(name, skip, branch):
        check_bound(magnitude(skip) + magnitude(branch))
        value = skip + branch
        if np.any(value < -I32_RANGE) or np.any(value >= I32_RANGE):
            raise ValueError(f"residual exceeds signed 32 bits for {name}")
        w.equation(name + ".add", (1, skip), (1, branch), (-1, value))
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
    up = linear("mlp.up_proj", y)
    gated = w.q10_chain("mlp.gated", products(gate, up), (1, gate, up))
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


class Relations:
    """Write arithmetic and lookup inputs for the CPU reduction test driver."""

    def __init__(self, stream, shape, rotary=None):
        self.stream = stream
        self.counts = [0, 0]
        self.statement_only = rotary is not None
        stream.write(b"QWENPUB2" if self.statement_only else b"QWENBLK4")
        stream.write(struct.pack("<QQQQQ", *shape))
        if self.statement_only:
            for column in rotary:
                stream.write(column.astype("<i8", copy=False).tobytes())

    def finish(self):
        self.stream.write(struct.pack("<BQQ", 0, *self.counts))

    def header(self, kind, name):
        self.counts[kind - 1] += 1
        tag = name.encode()
        self.stream.write(struct.pack("<BQ", kind, len(tag)))
        self.stream.write(tag)

    def row(self, name, coefficients, terms, summed=0):
        # The final 'summed' axes are contracted before the zero check.
        factors = np.broadcast_arrays(*(v for pair in terms for v in pair))
        dims = factors[0].shape
        domain = tuple(1 << (n - 1).bit_length() for n in dims)
        self.header(1, name)
        self.stream.write(struct.pack("<QQQ", int(np.prod(domain, dtype=np.int64)),
                                      int(np.prod(domain[len(dims)-summed:], dtype=np.int64)),
                                      len(coefficients)))
        self.stream.write(struct.pack(f"<{len(coefficients)}q", *coefficients))
        if self.statement_only:
            return
        pad = tuple((0, n - m) for m, n in zip(dims, domain))
        for values in factors:
            if dims != domain:
                values = np.pad(values, pad)
            self.stream.write(values.astype("<i8", copy=False).tobytes())

    def lookup(self, name, address, table):
        self.header(2, name)
        shape = (1,) * (4 - address.ndim) + address.shape
        self.stream.write(struct.pack("<QQ4Q", address.size, len(table), *shape))
        if not self.statement_only:
            self.stream.write(address.astype("<i8", copy=False).tobytes())
        self.stream.write(table.astype("<i8", copy=False).tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("token", type=int, nargs="+")
    p.add_argument("--trace", type=Path, help="write block witnesses and model weights as a NumPy archive")
    p.add_argument("--relations", type=Path, help="write sumcheck and Shout test inputs")
    p.add_argument("--statement", type=Path, help="generate the verifier-owned public relation manifest")
    args = p.parse_args()
    outputs = [path.resolve() for path in (args.statement, args.relations, args.trace) if path]
    if args.relations:
        outputs.append(args.relations.with_suffix(".qa").resolve())
    if len(set(outputs)) != len(outputs):
        p.error("statement, fixture, shared attention sidecar, and trace paths must differ")
    if args.statement:
        cfg = json.loads((args.checkpoint / "config.json").read_text())
        positions = np.arange(len(args.token))
        with args.statement.open("wb") as stream:
            plan = Relations(stream, shape_of(cfg, len(positions)), rotary_tables(cfg, positions))
            block(cfg, statement_weights(cfg),
                  np.zeros((len(positions), cfg["hidden_size"]), dtype=np.int64), positions, plan)
            plan.finish()
        if not args.relations and not args.trace:
            return
    cfg, weights, source = load(args.checkpoint, 0, args.token)
    if args.relations:
        with args.relations.open("wb") as stream:
            relations = Relations(stream, shape_of(cfg, len(args.token)))
            output, witness, public = block(cfg, weights, source, np.arange(len(args.token)), relations)
            relations.finish()
        with args.relations.with_suffix(".qa").open("wb") as stream:
            for name in ("rope.q.output", "rope.k.output", "self_attn.v_proj.output",
                         "attention.rounded_division.output", "self_attn.q_norm.gain.output",
                         "self_attn.k_norm.gain.output", "attention.full_scores",
                         "attention.selector", "attention.max", "attention.max_index",
                         "attention.max_causal_slack", "attention.nonnegative_gap",
                         "attention.exp_address_remainder", "attention.exp_raw_address",
                         "attention.exp.address", "attention.exp_clip_excess",
                         "attention.weights", "attention.denominator"):
                stream.write(witness.columns[name].astype("<i8", copy=False).tobytes())
    else:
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
