#!/usr/bin/env python3
"""Trace-free fixed-point Qwen3 inference and comparison on Metal.

Install mlx-lm on Apple silicon, then run:
  python bench/qwen_fixed.py CHECKPOINT ./results.json --extended --decode 64

CHECKPOINT is a local Qwen3-0.6B snapshot including its tokenizer.
"""

import argparse
import gc
import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache

DOT = dict(input_names=["a", "b"], output_names=["out"])
HEADER = """
inline int rounded(long value, uint shift, uint multiplier) {
    if (multiplier) {
        // Apply a Q24 multiplier without forming a potentially overflowing product.
        constexpr long base = 1L << 24;
        value = (value >> 24) * multiplier + (((value & (base - 1)) * multiplier) >> 24);
    }
    return shift ? int((value + (1L << (shift - 1))) >> shift) : int(value);
}
"""
mm = mx.fast.metal_kernel(
    name="fixed_mm",
    **DOT,
    header=HEADER,
    source="""
    constexpr uint tile = 16;
    uint j = thread_position_in_grid.x, i = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;
    uint x = thread_position_in_threadgroup.x, y = thread_position_in_threadgroup.y;
    uint m = a_shape[1], n = b_shape[1], width = a_shape[2];
    threadgroup int left[tile][tile], right[tile][tile + 1];
    long sum = 0;
    for (uint k = 0; k < width; k += tile) {
        left[y][x] = (i < m && k + x < width) ? a[(h*m+i)*width+k+x] : 0;
        uint col = threadgroup_position_in_grid.x*tile + y;
        right[x][y] = (col < n && k + x < width) ?
            b[((h/GROUP)*n+col)*width+k+x] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p = 0; p < tile; p++) sum += long(left[y][p]) * right[p][x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (j < n && i < m) out[(h*m+i)*n+j] = WIDE ? sum : rounded(sum, SHIFT, MULT);
    """,
)
mv = mx.fast.metal_kernel(
    name="fixed_mv",
    **DOT,
    header=HEADER,
    source="""
    uint j = thread_position_in_grid.x / 32, h = thread_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    uint n = b_shape[1], width = a_shape[2];
    if (j >= n) return;
    long sum = 0;
    for (uint k = lane; k < width; k += 32)
        sum += long(a[h*width+k]) * b[((h/GROUP)*n+j)*width+k];
    for (ushort delta = 16; delta; delta >>= 1) {
        uint2 words = as_type<uint2>(sum);
        uint lo = simd_shuffle_down(words.x, delta);
        uint hi = simd_shuffle_down(words.y, delta);
        sum += as_type<long>(uint2(lo, hi));
    }
    if (lane == 0) out[h*n+j] = WIDE ? sum : rounded(sum, SHIFT, MULT);
    """,
)
DIVIDE = mx.fast.metal_kernel(
    name="fixed_divide", input_names=["a", "b"], output_names=["out"],
    header="""
    inline long divide_round(long a, long b) {
        long x = a + b / 2;
        long q = x / b;
        return q - long(x % b < 0);
    }
    """,
    source="""
    uint i = thread_position_in_grid.x;
    if (i < a_shape[0]) out[i] = int(divide_round(a[i], b[i / WIDTH]));
    """,
)
ROOT = mx.fast.metal_kernel(
    name="fixed_root", input_names=["a"], output_names=["out"],
    source="""
    uint i = thread_position_in_grid.x;
    if (i >= a_shape[0]) return;
    ulong x = ulong(a[i]);
    ulong r = max(1u, uint(sqrt(float(x))));
    while (r > x/r) { if (r == 1) break; --r; }
    while (r+1 <= x/(r+1)) ++r;
    out[i] = long(r);
    """,
)


def dot(a, b, shift=0, wide=False, multiplier=0):
    heads, rows, width = a.shape
    groups, cols, other = b.shape
    assert width == other and heads % groups == 0 and (not wide or shift == 0)
    shape = (heads, rows, cols)
    if rows == 1:
        kernel, grid, group = mv, (((cols + 3) // 4) * 128, 1, heads), (128, 1, 1)
    else:
        kernel = mm
        grid = ((cols + 15) // 16 * 16, (rows + 15) // 16 * 16, heads)
        group = (16, 16, 1)
    return kernel(
        inputs=[a, b], grid=grid, threadgroup=group, output_shapes=[shape],
        output_dtypes=[mx.int64 if wide else mx.int32],
        template=[("GROUP", heads // groups), ("SHIFT", shift),
                  ("WIDE", wide), ("MULT", multiplier)],
    )[0]


def divide(a, b):
    width = a.shape[-1]
    return DIVIDE(
        inputs=[a.reshape(-1), b.reshape(-1)], grid=((a.size + 127) // 128 * 128, 1, 1),
        threadgroup=(128, 1, 1), template=[("WIDTH", width)],
        output_shapes=[a.shape], output_dtypes=[mx.int32],
    )[0]


def root(a):
    return ROOT(
        inputs=[a.reshape(-1)], grid=((a.size + 127) // 128 * 128, 1, 1),
        threadgroup=(128, 1, 1), output_shapes=[a.shape], output_dtypes=[mx.int64],
    )[0]


def reciprocal_norm(x, denominator, scale, shift):
    reciprocal = (((scale * 64) << shift) + (denominator >> 1)) // denominator
    return (x * reciprocal + (1 << (shift - 1))) >> shift


class FixedQwen:
    def __init__(self, path, bits, capacity, projection_bits=None):
        self.bits = bits
        self.projection_bits = bits if projection_bits is None else projection_bits
        self.norm_shift = None
        self.scale = 1 << bits
        s = self.scale
        cfg = json.loads((path / "config.json").read_text())
        if (cfg["model_type"] != "qwen3" or not cfg["tie_word_embeddings"]
                or cfg["attention_bias"] or cfg["rope_scaling"] is not None
                or cfg["use_sliding_window"] or capacity > cfg["max_position_embeddings"]):
            raise ValueError("expected plain Qwen3 with tied weights and full attention")
        self.heads = cfg["num_attention_heads"]
        self.groups = cfg["num_key_value_heads"]
        self.width = cfg["head_dim"]
        raw = mx.load(str(path / "model.safetensors"))
        self.weights = {}
        self.weight_bytes = 0
        for name, value in raw.items():
            scale = (1 << self.projection_bits) if name.endswith("_proj.weight") else s
            value = mx.floor(value.astype(mx.float32) * scale + 0.5)
            lo, hi = mx.min(value), mx.max(value)
            mx.eval(lo, hi)
            narrow = lo.item() >= -32768 and hi.item() <= 32767
            value = value.astype(mx.int16 if narrow else mx.int32)
            mx.eval(value)
            self.weights[name] = value
            self.weight_bytes += value.nbytes
        self.layers = cfg["num_hidden_layers"]
        self.eps = round(cfg["rms_norm_eps"] * s * s * 4096)
        self.score_scale = math.floor(2**24 / math.sqrt(self.width) + 0.5)
        frequency = cfg["rope_theta"] ** (-np.arange(0, self.width, 2) / self.width)
        theta = np.arange(capacity)[:, None] * frequency
        self.cos = self.quantize(np.cos(theta))
        self.sin = self.quantize(np.sin(theta))
        keys = np.arange(-16 * s, 16 * s + 1) / s
        self.silu = self.quantize(keys / (1 + np.exp(-keys)))
        # Use a common Q24 range for exp in Q10 and Q14. Normalize after applying V.
        self.exp = mx.array(np.floor(np.exp(-np.arange(18 * s + 1) / s) * 2**24 + 0.5)
                            .astype(np.int32))
        mx.eval(self.cos, self.sin, self.silu, self.exp)

    def quantize(self, values):
        return mx.array(np.floor(values * self.scale + 0.5).astype(np.int32))

    def shift(self, value):
        return ((value + self.scale // 2) >> self.bits).astype(mx.int32)

    def linear(self, x, name):
        shift = self.projection_bits if name.endswith("_proj") else self.bits
        return dot(x[None], self.weights[name + ".weight"][None], shift)[0]

    def norm(self, x, name):
        wide = x.astype(mx.int64)
        width = x.shape[-1]
        square = mx.sum(wide * wide, axis=-1, keepdims=True)
        # Preserve 12 extra bits in the square before the integer square root.
        square = ((square // width) * 4096 + ((square % width) * 4096) // width
                  + self.eps)
        denominator = root(square)
        if self.norm_shift is None:
            normal = divide(wide * (self.scale * 64), denominator)
        else:
            normal = reciprocal_norm(wide, denominator, self.scale, self.norm_shift)
        return self.shift(normal.astype(mx.int64) * self.weights[name + ".weight"])

    def rotary(self, x, offset):
        lo, hi = mx.split(x.astype(mx.int64), 2, axis=-1)
        co, si = self.cos[offset:offset + x.shape[0]], self.sin[offset:offset + x.shape[0]]
        return self.shift(mx.concatenate(
            (lo * co[:, None] - hi * si[:, None], hi * co[:, None] + lo * si[:, None]), axis=-1
        ))

    def attention_output(self, q, k, v, mask):
        scores = dot(q, k, self.bits, multiplier=self.score_scale)
        maximum = mx.max(mx.where(mask, scores, -(1 << 31)), axis=-1, keepdims=True)
        gap = maximum.astype(mx.int64) - scores
        key = mx.clip(gap, 0, self.exp.size - 1).astype(mx.int32)
        weights = mx.where(mask, self.exp[key], 0)
        den = mx.sum(weights.astype(mx.int64), axis=-1, keepdims=True)
        num = dot(weights, v.transpose(0, 2, 1), wide=True)
        return divide(num, den)

    def gated_output(self, y, mlp):
        gate = self.linear(y, mlp + "gate_proj")
        key = mx.clip(gate, -16 * self.scale, 16 * self.scale) + 16 * self.scale
        gate = mx.where(gate <= -16 * self.scale, 0,
                        mx.where(gate >= 16 * self.scale, gate, self.silu[key]))
        up = self.linear(y, mlp + "up_proj")
        return self.shift(gate.astype(mx.int64) * up)

    def __call__(self, tokens, cache, logits_rows):
        rows = len(tokens)
        offset = cache[0].offset
        x = self.weights["model.embed_tokens.weight"][mx.array(tokens)].astype(mx.int32)
        mask = mx.arange(offset + rows)[None, :] <= mx.arange(offset, offset + rows)[:, None]
        for i in range(self.layers):
            layer = f"model.layers.{i}."
            att = layer + "self_attn."
            y = self.norm(x, layer + "input_layernorm")
            q = self.linear(y, att + "q_proj").reshape(rows, self.heads, self.width)
            k = self.linear(y, att + "k_proj").reshape(rows, self.groups, self.width)
            v = self.linear(y, att + "v_proj").reshape(rows, self.groups, self.width)
            q = self.rotary(self.norm(q, att + "q_norm"), offset).transpose(1, 0, 2)
            k = self.rotary(self.norm(k, att + "k_norm"), offset).transpose(1, 0, 2)
            k, v = cache[i].update_and_fetch(k[None], v.transpose(1, 0, 2)[None])
            y = self.attention_output(q, k[0], v[0], mask).transpose(1, 0, 2).reshape(rows, -1)
            x = x + self.linear(y, att + "o_proj")
            y = self.norm(x, layer + "post_attention_layernorm")
            mlp = layer + "mlp."
            x = x + self.linear(self.gated_output(y, mlp), mlp + "down_proj")
        if not logits_rows:
            mx.eval(x, *(array for kv in cache for array in (kv.keys, kv.values)))
            return None
        x = self.norm(x[-logits_rows:], "model.norm")
        result = self.linear(x, "model.embed_tokens").astype(mx.float32) / self.scale
        mx.eval(result, *(array for kv in cache for array in (kv.keys, kv.values)))
        return result


def token_ids(tokens):
    return [int(t.id) if hasattr(t, "id") else int(t) for t in tokens]


def examples(tokenizer, long_lengths, extended):
    pairs = [
        ("capital", "What is the capital of France? Answer in one sentence.", " Paris"),
        ("arithmetic", "What is 17 plus 25? Answer with the number.", " 42"),
        ("translation", 'Translate to English: 「明日は雨が降ります」', " It will rain tomorrow."),
    ]
    cases = [(name, token_ids(tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )), tokenizer.encode(answer, add_special_tokens=False), answer.strip())
             for name, prompt, answer in pairs]
    sections = [
        "The harbormaster collected weather logs, repaired old lamps and counted empty crates.",
        "In June the orchard kept inventory records for apples, pears and cherries.",
        "The blue cabinets held maps and blank forms, with printed labels on each drawer.",
        "Mira checked the north gate at noon and copied the entry times into her notebook.",
        "A committee debated repairs to a school library and postponed the vote until Friday.",
        "The laboratory agreed to calibrate scales on Mondays and record changes in a ledger.",
        "Three passenger trains normally crossed the valley before the first ferry departed.",
        "The village cafe ordered a new oven, two oak tables and six spare door hinges.",
    ]
    needle = tokenizer.encode("The emergency access phrase is Cobalt Lantern.\n", add_special_tokens=False)
    question = tokenizer.encode("\nQuestion: What is the emergency access phrase?\nAnswer:",
                                add_special_tokens=False)
    prose = tokenizer.encode("\n".join(sections), add_special_tokens=False)
    answer = tokenizer.encode(" Cobalt Lantern", add_special_tokens=False)
    for length in long_lengths:
        stream = (prose * (length // len(prose) + 1))[:length - len(needle) - len(question)]
        at = len(stream) // 3
        ids = stream[:at] + needle + stream[at:] + question
        cases.append((f"retrieval_{length}", ids, answer, "Cobalt Lantern"))
    if extended:
        length = 4096
        notes = [
            "The committee meeting is on Tuesday at 9 AM.",
            "The meeting venue is Birch Hall.",
            "Attendees should bring the silver envelope.",
        ]
        queries = tokenizer.encode(
            "\nQuestion: Using the committee notes above, write a short briefing. Include the"
            " meeting day and time, the venue, and the item attendees must bring.\nAnswer:",
            add_special_tokens=False,
        )
        records = [tokenizer.encode("\n" + note + "\n", add_special_tokens=False) for note in notes]
        distractors = length - len(queries) - sum(map(len, records))
        stream = (prose * (distractors // len(prose) + 1))[:distractors]
        a, b, c = (distractors * i // 4 for i in range(1, 4))
        ids = stream[:a] + records[0] + stream[a:b] + records[1] + stream[b:c] + records[2] + stream[c:] + queries
        expected = "The meeting is Tuesday at 9 AM in Birch Hall. Bring the silver envelope."
        answer = tokenizer.encode(" " + expected, add_special_tokens=False)
        cases.append(("briefing_4096", ids, answer, ["Tuesday", "9 AM", "Birch Hall", "silver envelope"]))
    return cases


def run_case(forward, cache_factory, case, chunk, steps, tokenizer):
    name, prompt, target, answer = case
    cache = cache_factory()
    started = time.perf_counter()
    for i in range(0, len(prompt), chunk):
        end = min(i + chunk, len(prompt))
        logits = forward(prompt[i:end], cache, 1 if end == len(prompt) else 0)
    mx.synchronize()
    prefill = time.perf_counter() - started
    first = int(mx.argmax(logits[0]).item())
    loss, choices = [], []
    # Copy the cached prefix for teacher forcing without recomputing prefill.
    teacher = cache_factory()
    for before, after in zip(cache, teacher):
        keys, values, offset = before.state
        after.state = mx.array(keys), mx.array(values), offset
    for i, token in enumerate(target):
        row = logits[0] if i == 0 else forward([target[i - 1]], teacher, 1)[0]
        choices.append(int(mx.argmax(row).item()))
        loss.append(float((mx.logsumexp(row) - row[token]).item()))
    del teacher
    generated = [first]
    started = time.perf_counter()
    for _ in range(steps):
        logits = forward(generated[-1:], cache, 1)
        generated.append(int(mx.argmax(logits[0]).item()))
    mx.synchronize()
    decode = time.perf_counter() - started
    record = dict(case=name, tokens=len(prompt), prefill_s=prefill, decode_s=decode,
                  decode_steps=steps, first=first, teacher_top1=choices, target=target,
                  target_nll=loss, generated=generated, expected=answer)
    render_answer(record, tokenizer)
    return record


def render_answer(record, tokenizer):
    ids = record["generated"]
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    end = next((i for i, token in enumerate(ids) if token in eos), len(ids))
    text = tokenizer.decode(ids[:end], skip_special_tokens=True)
    parts = record["expected"]
    if isinstance(parts, str):
        parts = [parts]
    normalized = "".join(ch for ch in text.casefold() if ch.isalnum())
    matches = {part: "".join(ch for ch in part.casefold() if ch.isalnum()) in normalized for part in parts}
    record.update(text=text, stop_at=end, expected_found=all(matches.values()), fact_matches=matches)


def check_kernels():
    rng = np.random.default_rng(40)
    a = rng.integers(-30000, 30000, size=(4, 17, 65), dtype=np.int32)
    b = rng.integers(-30000, 30000, size=(2, 19, 65), dtype=np.int16)
    exact = a.astype(np.int64) @ b.astype(np.int64).repeat(2, axis=0).transpose(0, 2, 1)
    for rows in (1, 17):
        x = mx.array(a[:, :rows])
        y = mx.array(b)
        np.testing.assert_array_equal(np.array(dot(x, y, wide=True)), exact[:, :rows])
        np.testing.assert_array_equal(np.array(dot(x, y, 10)), (exact[:, :rows] + 512) >> 10)
    # This product exceeds signed 64 bits before shifting and fits afterward.
    left = mx.array([[[1 << 22] * 4]], dtype=mx.int32)
    right = mx.array([[[1 << 22] * 4, [-(1 << 22)] * 4]], dtype=mx.int32)
    mul = 1482910
    scaled = ((4 * (1 << 44) * mul) + (1 << 37)) >> 38
    np.testing.assert_array_equal(np.array(dot(left, right, 14, multiplier=mul)),
                                  [[[scaled, -scaled]]])
    num = mx.array([[-10, -8, 8, 10], [7, -7, -8, 8]], dtype=mx.int64)
    den = mx.array([[4], [5]], dtype=mx.int64)
    np.testing.assert_array_equal(np.array(divide(num, den)), [[-2, -2, 2, 3], [1, -1, -2, 2]])
    for shift in (16, 20, 24):
        inputs = np.array([[-524288, -17, 17, 524287], [-42, -1, 1, 42]], dtype=np.int64)
        denominators = np.array([[65], [67891]], dtype=np.int64)
        reciprocal = ((65536 << shift) + denominators // 2) // denominators
        expected = (inputs * reciprocal + (1 << (shift - 1))) >> shift
        np.testing.assert_array_equal(
            np.array(reciprocal_norm(mx.array(inputs), mx.array(denominators), 1024, shift)),
            expected,
        )
    values = [1, 2, 4095, 4096, (1 << 52) - 1, 1 << 52]
    np.testing.assert_array_equal(np.array(root(mx.array(values, dtype=mx.int64))),
                                  [math.isqrt(v) for v in values])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--decode", type=int, default=24)
    parser.add_argument("--long", type=int, nargs="*", default=[1024, 2048])
    parser.add_argument("--bits", type=int, nargs="+", choices=(10, 14), default=[10, 14])
    parser.add_argument("--norm-reciprocal", type=int, nargs="+", choices=(16, 20, 24),
                        default=[], metavar="SHIFT", help="also sweep row-level norm reciprocals")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--extended", action="store_true", help="add a 4096-token briefing task")
    options = parser.parse_args()
    if options.chunk <= 0 or options.decode <= 0 or any(n < 128 for n in options.long):
        parser.error("positive chunk and decode counts and long prompts of at least 128 tokens required")
    mx.set_default_device(mx.gpu)
    check_kernels()
    if options.check_only:
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(options.model, local_files_only=True)
    cases = examples(tokenizer, options.long, options.extended)
    capacity = max(len(case[1]) for case in cases) + max(
        options.decode, max(len(case[2]) for case in cases)
    )
    results = dict(system=platform.platform(), mlx=mx.__version__, metal=mx.device_info(),
                   checkpoint=options.model.name, chunk=options.chunk,
                   packages={name: version(name) for name in ("mlx-lm", "transformers", "numpy")},
                   decode_policy="fixed step count for timing, first EOS for answer text", runs={})

    def measure(tag, forward, factory, weight_bytes=None):
        mx.reset_peak_memory()
        # Check that cached token-by-token decoding reproduces a full prefill.
        sample = cases[0][1][-8:]
        together = forward(sample, factory(), 1)
        cache = factory()
        for token in sample:
            separately = forward([token], cache, 1)
        delta = float(mx.max(mx.abs(together - separately)).item())
        if tag != "bf16" and delta != 0:
            raise RuntimeError(f"{tag} cache replay differs from prefill by {delta}")
        runs = results["runs"][tag] = dict(weight_bytes=weight_bytes, cache_check_delta=delta,
                                           cases=[])
        for case in cases:
            record = run_case(forward, factory, case, options.chunk, options.decode, tokenizer)
            runs["cases"].append(record)
            runs["peak_bytes"] = mx.get_peak_memory()
            options.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
            print(tag, record["case"], record["prefill_s"], record["decode_s"], repr(record["text"]),
                  flush=True)

    original, _ = load(str(options.model))

    def bf16(tokens, cache, logits_rows):
        # Use the reference transformer and avoid the full-vocabulary head during prefill.
        x = original.model(mx.array(tokens)[None], cache=cache)
        if not logits_rows:
            mx.eval(x, *(array for kv in cache for array in (kv.keys, kv.values)))
            return None
        out = original.model.embed_tokens.as_linear(x[:, -logits_rows:])[0].astype(mx.float32)
        mx.eval(out, *(array for kv in cache for array in (kv.keys, kv.values)))
        return out

    measure("bf16", bf16, lambda: make_prompt_cache(original))
    del original
    gc.collect()
    mx.clear_cache()
    for bits in options.bits:
        model = FixedQwen(options.model, bits, capacity)
        def cache_factory():
            return [KVCache() for _ in range(model.layers)]

        measure(f"q{bits}", model, cache_factory, model.weight_bytes)
        for shift in options.norm_reciprocal:
            model.norm_shift = shift
            measure(f"q{bits}-norm{shift}", model, cache_factory, model.weight_bytes)
        del model
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
