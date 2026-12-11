#!/usr/bin/env python3
"""Measure checkpoint-fixed full/local Qwen3 attention masks using the Metal reference."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_precision_sweep import Precision, evaluate, summarize
from qwen_qk_shift import AttentionScales


@dataclass(frozen=True)
class Mask:
    window: int = 1024
    local_heads: int = 0
    selection: str = "ranked"


class SparseModel(AttentionScales):
    mask = Mask()
    calibrating = False
    sinks = 32

    def __call__(self, tokens, cache, logits_rows):
        self.layer = 0
        return super().__call__(tokens, cache, logits_rows)

    def configure_mask(self, config, rankings=None):
        self.mask = config
        self.local = []
        for layer in range(self.layers):
            if not config.local_heads:
                local = []
            elif config.selection == "interleaved":
                local = [h for h in range(self.heads) if h % 2 == layer % 2][:config.local_heads]
            elif config.selection == "groups":
                scores = rankings[config.window][layer].reshape(self.groups, -1).mean(axis=1)
                groups = np.argsort(scores, kind="stable")[:config.local_heads // (self.heads // self.groups)]
                local = [int(g) * (self.heads // self.groups) + offset for g in groups
                         for offset in range(self.heads // self.groups)]
            else:
                local = np.argsort(rankings[config.window][layer], kind="stable")[:config.local_heads].tolist()
            self.local.append(local)
        self.device_local = [mx.array([h in row for h in range(self.heads)])[:, None, None]
                             for row in self.local]

    def attention_output(self, q, k, v, mask):
        layer = self.layer
        self.layer += 1
        if not self.calibrating and (not self.mask.local_heads or k.shape[1] <= self.mask.window):
            return super().attention_output(q, k, v, mask)

        shift = self.exp_shift + self.precision.exp_stride - self.query_shift - self.key_shift
        scores = qwen.dot(q, k, wide=True)
        values = v.transpose(0, 2, 1)
        positions = mx.arange(k.shape[1])
        queries = mx.arange(k.shape[1] - q.shape[1], k.shape[1])

        def local_mask(window):
            return mask & ((positions < self.sinks) | (positions >= queries[:, None] - window + 1))

        def weighted(visible):
            maximum = mx.max(mx.where(visible, scores, -(1 << 62)), axis=-1, keepdims=True)
            address = mx.clip((maximum - scores) >> shift, 0, self.exp.size - 1).astype(mx.int32)
            weights = mx.where(visible, self.exp[address], 0)
            return qwen.divide(qwen.dot(weights, values, wide=True),
                               mx.sum(weights.astype(mx.int64), axis=-1, keepdims=True))

        if self.calibrating:
            full = weighted(mask)
            if k.shape[1] == self.calibration_end:
                full_float = full.astype(mx.float32)
                energy = np.array(mx.sum(full_float * full_float, axis=(1, 2)), dtype=np.float64)
                for window, totals in self.calibration.items():
                    if window >= k.shape[1]:
                        continue
                    difference = weighted(local_mask(window)).astype(mx.float32) - full_float
                    totals[layer, :, 0] += np.array(mx.sum(difference * difference, axis=(1, 2)))
                    totals[layer, :, 1] += energy
            return full

        visible = mx.where(self.device_local[layer], local_mask(self.mask.window), mask)
        return weighted(visible)


def saved_pairs(tokens, window, sink_tokens):
    return sum(max(0, length - window - sink_tokens) for length in range(1, tokens + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "corpus", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    corpus = tokenizer.encode("".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()),
                              add_special_tokens=False, verbose=False)
    model = SparseModel(args.checkpoint, 4160)
    model.configure(Precision(norm=14, exp=7, exp_stride=4, rope=4, gate=4))
    model.exp = mx.minimum(model.exp, 127)
    model.query_shift, model.key_shift = 6, 2
    assert (model.heads, model.groups) == (16, 8)
    prior = json.loads(args.reference.read_text())
    digest = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    assert prior["checkpoint"] == args.checkpoint.name and prior["corpus_sha256"] == digest
    baseline = prior["holdout"]["q6_k2"]["windows"]

    cases = {
        "full": Mask(),
        "interleaved_8_w1024": Mask(1024, 8, "interleaved"),
        "grouped_8_w1024": Mask(1024, 8, "groups"),
        "ranked_4_w1024": Mask(1024, 4),
        "ranked_8_w1024": Mask(1024, 8),
        "ranked_12_w1024": Mask(1024, 12),
        "ranked_8_w2048": Mask(2048, 8),
        "ranked_16_w1024": Mask(1024, 16),
    }
    result = dict(checkpoint=args.checkpoint.name, corpus_sha256=digest, sinks=model.sinks,
                  device=mx.device_info()["device_name"], qk_shift=[6, 2], reference=args.reference.name,
                  baseline_holdout=summarize(baseline), screen={}, holdout={},
                  generation={"full": prior["generation"]["q6_k2"]}, structural_counts={})
    for name, config in cases.items():
        result["structural_counts"][name] = {
            tokens: dict(omitted_pairs=config.local_heads * saved_pairs(tokens, config.window, model.sinks),
                         omitted_pair_digits=8 * config.local_heads * saved_pairs(tokens, config.window, model.sinks))
            for tokens in (128, 1024, 2048, 4096)
        }

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.output)

    model.configure_mask(Mask())
    model.calibrating = True
    model.calibration = {window: np.zeros((model.layers, model.heads, 2), dtype=np.float64)
                         for window in (1024, 2048)}
    calibration = ((0, 3072), (20000, 3072), (41000, 4096))
    for offset, length in calibration:
        model.calibration_end = length
        evaluate(model, corpus, (offset,), (length,))
        print("calibrated", offset, length, flush=True)
    model.calibrating = False
    rankings = {width: values[..., 0] / np.maximum(values[..., 1], 1)
                for width, values in model.calibration.items()}
    result["calibration"] = dict(samples=calibration,
                                 relative_output_error={w: r.tolist() for w, r in rankings.items()})
    save()

    def measure(stage, name, offsets, contexts, control):
        model.configure_mask(cases[name], rankings)
        windows = evaluate(model, corpus, offsets, contexts)
        if control:
            for row, base in zip(windows, control, strict=True):
                if row["context"] <= cases[name].window or name == "full":
                    assert row == base
        score = summarize(windows, control)
        assert math.isfinite(score["perplexity"])
        result[stage][name] = dict(window=cases[name].window, selection=cases[name].selection,
                                  local_heads=model.local, summary=score, windows=windows)
        save()
        print(stage, name, score, flush=True)

    for name in cases:
        control = result["screen"].get("full", {}).get("windows")
        measure("screen", name, (8000,), (1024, 2048, 3072), control)
    equal_savings = ("interleaved_8_w1024", "grouped_8_w1024", "ranked_8_w1024")
    best_eight = min(equal_savings, key=lambda name: result["screen"][name]["summary"]["nll"])
    finalists = list(dict.fromkeys(("ranked_8_w1024", best_eight, "ranked_4_w1024",
                                    "ranked_8_w2048", "ranked_12_w1024")))
    for name in finalists:
        measure("holdout", name, (54000, 76000), (1024, 2048, 4096), baseline)

    # Compare the requested cut, the best smaller cut, and the more aggressive cut.
    gentests = (best_eight, "ranked_8_w1024", "ranked_12_w1024",
                min(("ranked_4_w1024", "ranked_8_w2048"),
                    key=lambda name: result["holdout"][name]["summary"]["nll"]))
    for name in dict.fromkeys(gentests):
        model.configure_mask(cases[name], rankings)
        result["generation"][name] = []
        for case in qwen.examples(tokenizer, [4096], True)[-2:]:
            record = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                   case, 128, 32, tokenizer)
            result["generation"][name].append(record)
            save()
            print("generation", name, case[0], record["expected_found"], flush=True)


if __name__ == "__main__":
    main()
