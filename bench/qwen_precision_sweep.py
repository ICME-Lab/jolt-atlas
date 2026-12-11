#!/usr/bin/env python3
"""Screen fixed-point Qwen3 precision choices, then evaluate finalists at longer contexts.

Use the Apple silicon environment and WikiText-2 test split documented in
qwen_norm_precision.py. The first run writes screening, holdout and generation
data. A second run with --baseline-run reads that result and evaluates the
combined coarse-table experiment and the 6-bit exponential-weight control.
"""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_norm_precision import Model as FusedNormModel, score_contexts


@dataclass(frozen=True)
class Precision:
    norm: int = 16
    exp: int = 12
    exp_stride: int = 0
    rope: int = 10
    gate: int = 10
    gated_limit: int = 0


class Model(FusedNormModel):
    def __init__(self, checkpoint, capacity, tensor_bits=10, projection_bits=None):
        super().__init__(checkpoint, tensor_bits, capacity, projection_bits)
        config = json.loads((checkpoint / "config.json").read_text())
        frequency = config["rope_theta"] ** (-np.arange(0, self.width, 2) / self.width)
        angles = np.arange(capacity)[:, None] * frequency
        self.angles = np.cos(angles), np.sin(angles)
        self.exp_shift = round(math.log2(self.scale**2 * math.sqrt(self.width) / 256))
        self.gated_width = config["intermediate_size"]

    def configure(self, precision):
        self.precision = precision
        self.norm_shift = precision.norm
        self.rope_tables = [mx.array(np.floor(x * (1 << precision.rope) + 0.5).astype(np.int32))
                            for x in self.angles]
        step = (1 << (self.exp_shift + precision.exp_stride)) / (self.scale**2 * math.sqrt(self.width))
        raw = np.floor((1 << precision.exp) * np.exp(-np.arange(4096) * step) + 0.5).astype(np.int32)
        table = np.trim_zeros(raw, trim="b")
        self.exp = mx.array(np.append(table, np.int32(0)))
        limit = 16 << precision.gate
        grid = np.arange(-limit, limit + 1)
        silu = np.floor(grid / (1 + np.exp(-grid / (1 << precision.gate))) + 0.5).astype(np.int32)
        silu[0], silu[-1] = 0, limit
        self.gate_table = mx.array(silu)
        self.observed_max = mx.array(0, dtype=mx.int32)
        self.clipped = mx.array(0, dtype=mx.int32)
        mx.eval(*self.rope_tables, self.exp, self.gate_table)

    def attention_output(self, q, k, v, mask):
        scores = qwen.dot(q, k, wide=True)
        maximum = mx.max(mx.where(mask, scores, -(1 << 62)), axis=-1, keepdims=True)
        gap = (maximum - scores) >> (self.exp_shift + self.precision.exp_stride)
        key = mx.clip(gap, 0, self.exp.size - 1).astype(mx.int32)
        weights = mx.where(mask, self.exp[key], 0)
        return qwen.divide(qwen.dot(weights, v.transpose(0, 2, 1), wide=True),
                           mx.sum(weights.astype(mx.int64), axis=-1, keepdims=True))

    def rotary(self, x, offset):
        shift = self.precision.rope
        lo, hi = mx.split(x.astype(mx.int64), 2, axis=-1)
        co, si = (table[offset:offset + len(x), None] for table in self.rope_tables)
        combined = mx.concatenate((lo * co - hi * si, hi * co + lo * si), axis=-1)
        return ((combined + (1 << (shift - 1))) >> shift).astype(mx.int32)

    def gated_output(self, y, mlp):
        bits = self.precision.gate
        shift = self.bits + self.projection_bits - bits
        gate = qwen.dot(y[None], self.weights[mlp + "gate_proj.weight"][None], shift)[0]
        limit = 16 << bits
        address = mx.clip(gate, -limit, limit) + limit
        activation = mx.where(gate <= -limit, 0, mx.where(gate >= limit, gate, self.gate_table[address]))
        up = self.linear(y, mlp + "up_proj")
        output = ((activation.astype(mx.int64) * up + (1 << (bits - 1))) >> bits).astype(mx.int32)
        if self.precision.gated_limit:
            limit = 1 << (self.precision.gated_limit - 1)
            self.clipped = self.clipped + mx.sum((output < -limit) | (output >= limit))
            output = mx.clip(output, -limit, limit - 1)
        self.observed_max = mx.maximum(self.observed_max, mx.max(mx.abs(output)))
        mx.eval(self.observed_max, self.clipped)
        return output


def rows_saved(model, precision, tokens, baseline_exp_entries):
    chunks = lambda bits: (bits + 3) // 4
    norm_width = 2 * model.weights["model.norm.weight"].size + (model.heads + model.groups) * model.width
    attn_width = model.heads * model.width
    rope_width = (model.heads + model.groups) * model.width
    exp_division = lambda bits: chunks((tokens * (2 << bits) - 1).bit_length())
    gap_width = 40  # The exported 24-bit-activation layer fixture used this bound.
    shift = model.exp_shift + precision.exp_stride
    exp_addr = lambda entries: chunks((entries - 1).bit_length())
    gate_addr = lambda bits: chunks((32 << bits).bit_length())
    per_cell_gate = (chunks(10) * 2 + gate_addr(10)
                     - chunks(20 - precision.gate) - chunks(precision.gate) - gate_addr(precision.gate))
    sizes = dict(
        norm=tokens * norm_width * (chunks(26) - chunks(10 + precision.norm)),
        attention_division=2 * tokens * attn_width * (exp_division(12) - exp_division(precision.exp)),
        attention_pair=model.heads * tokens * (tokens + 1) // 2 * (
            chunks(model.exp_shift) + chunks(gap_width - model.exp_shift)
            - chunks(shift) - chunks(gap_width - shift)
            + exp_addr(baseline_exp_entries) - exp_addr(model.exp.size)),
        rope=tokens * rope_width * (chunks(10) - chunks(precision.rope)),
        silu=tokens * model.gated_width * per_cell_gate,
    )
    # The clipping proof and the layout changes must be derived before claiming net savings.
    return sizes


def evaluate(model, corpus, offsets, contexts):
    result = []
    def cache_factory():
        return [qwen.KVCache() for _ in range(model.layers)]
    for offset in offsets:
        target = corpus[offset:offset + contexts[-1] + 1]
        for context, score in score_contexts(model, cache_factory, target, contexts, 128).items():
            result.append(dict(offset=offset, context=context, count=len(score["top1"]),
                               nll=float(np.mean(score["losses"], dtype=np.float64)),
                               correct=int(np.count_nonzero(score["labels"] == score["top1"])),
                               top1=score["top1"].tolist()))
    return result


def summarize(windows, baseline=None):
    count = sum(row["count"] for row in windows)
    loss = sum(row["count"] * row["nll"] for row in windows) / count
    correct = sum(row["correct"] for row in windows)
    result = dict(count=count, nll=loss, perplexity=math.exp(loss), correct=correct)
    if baseline:
        base = summarize(baseline)
        result.update(delta_nll=loss - base["nll"], delta_correct=correct - base["correct"],
                      same_top1=sum(a == b for row, b_row in zip(windows, baseline, strict=True)
                                    for a, b in zip(row["top1"], b_row["top1"], strict=True)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-run", type=Path,
                        help="reuse the initial sweep and evaluate configurations suggested by it")
    parser.add_argument("--briefing", action="store_true", help="compare finalists with a longer decode budget")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    text = "".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    corpus = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    model = Model(args.checkpoint, 4096 + 41)
    baseline = Precision()
    model.configure(baseline)
    baseline_entries = model.exp.size
    data = dict(checkpoint=args.checkpoint.name, corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
                device=mx.device_info()["device_name"], variants={}, holdout={}, generation={})
    def save():
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    coarse = Precision(norm=14, exp=8, exp_stride=4, rope=8, gate=8)
    if args.briefing:
        case = qwen.examples(tokenizer, [], True)[-1]
        for name, precision in (("baseline", baseline), ("exp_stride4", Precision(exp_stride=4)),
                                ("coarse_combined", coarse)):
            model.configure(precision)
            output = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                   case, 128, 40, tokenizer)
            data["generation"][name] = [output]
            save()
            print("briefing", name, output["fact_matches"], repr(output["text"]), flush=True)
        return

    if args.baseline_run:
        reference = json.loads(args.baseline_run.read_text())
        if any(reference[key] != data[key] for key in ("checkpoint", "corpus_sha256")):
            raise ValueError("the reference sweep used a different checkpoint or corpus")
        base_windows = reference["holdout"]["baseline"]["windows"]
        candidates = {
            "exp6": Precision(exp=6),
            "coarse_combined": coarse,
        }
        for name, precision in candidates.items():
            model.configure(precision)
            windows = evaluate(model, corpus, (54000, 76000), (1024, 2048, 4096))
            totals = summarize(windows, base_windows)
            rows = {size: rows_saved(model, precision, size, baseline_entries)
                    for size in (512, 1024, 2048, 4096)}
            data["holdout"][name] = dict(precision=asdict(precision), windows=windows,
                                        summary=totals, saved_rows_per_layer=rows,
                                        exponent_entries=model.exp.size,
                                        gated_max_abs=int(model.observed_max.item()))
            save()
            print("refinement", name, totals, flush=True)
        for name, precision in candidates.items():
            model.configure(precision)
            data["generation"][name] = []
            cases = qwen.examples(tokenizer, [4096], True)[-2:]
            for case in cases:
                output = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                       case, 128, 16, tokenizer)
                data["generation"][name].append(output)
                save()
                print("generate", name, case[0], output["expected_found"], repr(output["text"]), flush=True)
        return

    variants = {"baseline": baseline}
    for key, values in dict(norm=(14, 10, 6), exp=(10, 8, 6, 4), exp_stride=(1, 3, 4),
                            rope=(8, 6, 4), gate=(8, 6, 4), gated_limit=(24, 22)).items():
        variants.update({f"{key}{value}": replace(baseline, **{key: value}) for value in values})
    variants.update(
        combined_mild=Precision(norm=14, exp=10, rope=8, gate=8),
        combined_medium=Precision(norm=14, exp=8, rope=8, gate=8),
        combined_strong=Precision(norm=10, exp=8, exp_stride=3, rope=6, gate=6),
    )

    for name, precision in variants.items():
        model.configure(precision)
        windows = evaluate(model, corpus, (8000, 31000), (512, 1024))
        original = data["variants"].get("baseline", {}).get("windows")
        totals = summarize(windows, original)
        rows = {size: rows_saved(model, precision, size, baseline_entries) for size in (512, 1024, 2048, 4096)}
        record = dict(precision=asdict(precision), windows=windows, summary=totals, saved_rows_per_layer=rows,
                      gated_max_abs=int(model.observed_max.item()), clipped=int(model.clipped.item()),
                      exponent_entries=model.exp.size)
        data["variants"][name] = record
        save()
        print("screen", name, totals, "rows saved at 4096", sum(rows[4096].values()),
              "gated max / clipped", record["gated_max_abs"], record["clipped"], flush=True)

    # Retain competing combinations and effective single changes for a held-back corpus comparison.
    eligible = [
        name for name, record in data["variants"].items()
        if name != "baseline" and record["summary"]["delta_nll"] <= 0.015
        and record["summary"]["delta_correct"] >= -6 and sum(record["saved_rows_per_layer"][4096].values()) > 0
    ]
    gain = lambda name: sum(data["variants"][name]["saved_rows_per_layer"][4096].values())
    combined = sorted((name for name in eligible if name.startswith("combined")), key=gain, reverse=True)
    single = sorted((name for name in eligible if not name.startswith("combined")), key=gain, reverse=True)
    finalists = list(dict.fromkeys(["baseline", *combined[:2], *single[:1], "norm14"]))
    data["finalists"] = finalists
    save()
    for name in finalists:
        model.configure(variants[name])
        windows = evaluate(model, corpus, (54000, 76000), (1024, 2048, 4096))
        totals = summarize(windows, data["holdout"].get("baseline", {}).get("windows"))
        data["holdout"][name] = dict(windows=windows, summary=totals,
                                    gated_max_abs=int(model.observed_max.item()), clipped=int(model.clipped.item()))
        save()
        print("holdout", name, totals, flush=True)

    model.configure(baseline)
    data["generation"]["baseline"] = []
    for case in qwen.examples(tokenizer, [512, 2048, 4096], False):
        output = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                               case, 128, 16, tokenizer)
        data["generation"]["baseline"].append(output)
        save()
        print("generate baseline", case[0], output["expected_found"], repr(output["text"]), flush=True)


if __name__ == "__main__":
    main()
