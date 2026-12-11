#!/usr/bin/env python3
"""Evaluate deferred Qwen3 MLP rounding together with earlier Q/K rounding."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_precision_sweep import Precision, evaluate, summarize
from qwen_qk_shift import AttentionScales


def wide_dot(x, weight):
    # The Metal integer matmul loads each operand into an int32 tile.
    # Two signed/unsigned 16-bit-place contributions reconstruct x exactly.
    low = (x & 65535).astype(mx.int32)
    high = (x >> 16).astype(mx.int32)
    return qwen.dot(low[None], weight[None], wide=True)[0] + (
        qwen.dot(high[None], weight[None], wide=True)[0] << 16
    )


class DeferredMlp(AttentionScales):
    defer = False

    def linear(self, x, name):
        if self.defer and name.endswith(".down_proj"):
            total = wide_dot(x, self.weights[name + ".weight"])
            shift = 2 * self.bits + self.precision.gate
            return ((total + (1 << (shift - 1))) >> shift).astype(mx.int32)
        return super().linear(x, name)

    def gated_output(self, y, mlp):
        if not self.defer:
            return super().gated_output(y, mlp)
        bits = self.precision.gate
        gate_shift = self.bits + self.projection_bits - bits
        gate = qwen.dot(y[None], self.weights[mlp + "gate_proj.weight"][None], gate_shift)[0]
        limit = 16 << bits
        address = mx.clip(gate, -limit, limit) + limit
        activation = mx.where(gate <= -limit, 0, mx.where(gate >= limit, gate, self.gate_table[address]))
        up = qwen.dot(y[None], self.weights[mlp + "up_proj.weight"][None], wide=True)[0]
        return activation.astype(mx.int64) * up


def check_wide_dot():
    rng = np.random.default_rng(6821)
    x = rng.integers(-(1 << 37), 1 << 37, size=(17, 3072), dtype=np.int64)
    w = rng.integers(-(1 << 14), 1 << 14, size=(19, 3072), dtype=np.int32)
    np.testing.assert_array_equal(np.array(wide_dot(mx.array(x), mx.array(w))), x @ w.astype(np.int64).T)


def costs(path, exact_path, inventory_path, variants):
    audit = json.loads(path.read_text())
    exact = json.loads(exact_path.read_text())
    assert audit["checkpoint"] == exact["checkpoint"]
    with inventory_path.open() as source:
        baseline = {int(row["tokens"]): int(row["shout_rows"]) for row in csv.DictReader(source)
                    if row["profile"] == "reuse"}
    attention = {(r["layer"], r["tokens"], r["q"], r["k"]): r["net_rows_removed"] for r in audit["attention"]}
    mlp = {r["layer"]: r["move_up_and_gate_product_rows_removed_per_token"] for r in audit["mlp"]}
    rms = {i: sum(r["remainder_digit_rows_removed_per_token"] + r["signed_output_digit_rows_removed_per_token"]
                  for r in exact["rms"] if r["layer"] == i) for i in mlp}
    rotary = {(r["tokens"], r["profile"]): r["remainder_digit_rows_removed"] for r in exact["rope"]}
    assert all(r["within_current_field_margin"] for r in audit["mlp"])
    records = {}
    for name, (defer, q, k) in variants.items():
        by_size = {}
        for tokens, old_rows in baseline.items():
            rope_profile = "compact" if q == k == 0 else f"q{q}_k{k}"
            rows = []
            for layer in mlp:
                rows.append(dict(layer=layer, rms=tokens * rms[layer],
                                 exact_rope=rotary[tokens, rope_profile],
                                 attention=attention[layer, tokens, q, k] if q or k else 0,
                                 mlp=tokens * mlp[layer] if defer else 0))
            totals = [sum(v for k, v in row.items() if k != "layer") for row in rows]
            by_size[tokens] = dict(baseline_layer1=old_rows, saved_layer1=totals[0],
                                   saved_total=sum(totals), layer_counts=rows)
        records[name] = by_size
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "corpus", "reference", "shift_cost", "exact_cost", "inventory", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--generate", nargs="+", help="add long generation cases to a completed run")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    check_wide_dot()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    tokens = tokenizer.encode("".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()),
                              add_special_tokens=False, verbose=False)
    model = DeferredMlp(args.checkpoint, 4160)
    model.configure(Precision(norm=14, exp=7, exp_stride=4, rope=4, gate=4))
    model.exp = mx.minimum(model.exp, 127)
    previous = json.loads(args.reference.read_text())
    digest = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    assert previous["checkpoint"] == args.checkpoint.name and previous["corpus_sha256"] == digest

    variants = {
        "exact_ranges": (False, 0, 0),
        "exact_ranges_q6_k2": (False, 6, 2),
        "exact_ranges_mlp": (True, 0, 0),
        "exact_ranges_mlp_q4_k0": (True, 4, 0),
        "exact_ranges_mlp_q6_k2": (True, 6, 2),
        "exact_ranges_mlp_q4_k4": (True, 4, 4),
        "exact_ranges_mlp_q8_k4": (True, 8, 4),
        "exact_ranges_mlp_q8_k8": (True, 8, 8),
    }
    result = dict(checkpoint=args.checkpoint.name, corpus_sha256=digest,
                  device=mx.device_info()["device_name"], variants=variants,
                  structural_counts=costs(args.shift_cost, args.exact_cost, args.inventory, variants),
                  screen={}, holdout={}, generation={})

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.output)

    def generate(name):
        model.defer, model.query_shift, model.key_shift = variants[name]
        result["generation"][name] = []
        for case in qwen.examples(tokenizer, [4096], True)[-2:]:
            record = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                   case, 128, 32, tokenizer)
            result["generation"][name].append(record)
            save()
            print("generation", name, case[0], record["expected_found"], flush=True)

    if args.generate:
        existing = json.loads(args.output.read_text())
        for key in ("checkpoint", "corpus_sha256"):
            if existing[key] != result[key]:
                raise ValueError(f"existing run has a different {key}")
        existing["structural_counts"] = result["structural_counts"]
        result = existing
        for name in args.generate:
            if name not in result["holdout"]:
                raise ValueError(f"{name} was not evaluated on the holdout")
            generate(name)
        return

    def measure(stage, name, offsets, contexts):
        model.defer, model.query_shift, model.key_shift = variants[name]
        windows = evaluate(model, tokens, offsets, contexts)
        baseline = previous[stage]["q10"]["windows"]
        if name == "exact_ranges":
            assert windows == baseline
        score = summarize(windows, baseline)
        result[stage][name] = dict(summary=score, windows=windows)
        save()
        print(stage, name, score, flush=True)

    for name in variants:
        measure("screen", name, (8000, 31000), (512, 1024))
    order = lambda name: result["screen"][name]["summary"]["nll"]
    long_candidates = ("exact_ranges_mlp_q4_k4", "exact_ranges_mlp_q8_k4", "exact_ranges_mlp_q8_k8")
    finalists = ("exact_ranges_mlp", "exact_ranges_mlp_q4_k0", "exact_ranges_mlp_q6_k2",
                 min(long_candidates, key=order))
    for name in finalists:
        measure("holdout", name, (54000, 76000), (1024, 2048, 4096))
    ranking = lambda name: result["holdout"][name]["summary"]["nll"]
    generation_candidates = ("exact_ranges_mlp", "exact_ranges_mlp_q6_k2", min(finalists[1:], key=ranking),
                             finalists[-1])
    for name in dict.fromkeys(generation_candidates):
        generate(name)


if __name__ == "__main__":
    main()
