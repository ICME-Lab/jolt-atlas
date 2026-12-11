#!/usr/bin/env python3
"""Compare fused RMSNorm reciprocal scales on the same fixed-point Qwen3 model.

Run on Apple silicon with mlx-lm, transformers, and pyarrow installed:
    python bench/qwen_norm_precision.py CHECKPOINT WIKITEXT2_TEST_PARQUET results.json

The corpus input is the Salesforce/wikitext wikitext-2-raw-v1 test split
from revision b08601e04326c79dfdd32d625aee71d232d685c3.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen


class Model(qwen.FixedQwen):
    def norm(self, x, name):
        wide = x.astype(mx.int64)
        width = x.shape[-1]
        square = mx.sum(wide * wide, axis=-1, keepdims=True)
        mean = (square // width) * 4096 + (square % width) * 4096 // width
        denominator = qwen.root(mean + self.eps)
        numerator = (self.scale * 64) << self.norm_shift
        reciprocal = (numerator + denominator // 2) // denominator
        shift = self.bits + self.norm_shift
        gain = self.weights[name + ".weight"]
        return ((wide * reciprocal * gain + (1 << (shift - 1))) >> shift).astype(mx.int32)


def score_contexts(model, cache_factory, tokens, contexts, chunk):
    cache = cache_factory()
    results = {}
    for start in range(0, contexts[-1], chunk):
        end = start + chunk
        logits = model(tokens[start:end], cache, chunk if end in contexts else 0)
        if logits is None:
            continue
        labels = mx.array(tokens[start + 1:end + 1])
        losses = mx.logsumexp(logits, axis=-1) - logits[mx.arange(chunk), labels]
        top1 = mx.argmax(logits, axis=-1)
        mx.eval(losses, top1)
        results[end] = dict(labels=np.array(labels), losses=np.array(losses), top1=np.array(top1))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("test_parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    chunk = 128
    contexts = (512, 1024, 2048, 4096)
    decode = 32
    columns = pq.read_table(args.test_parquet, columns=["text"])
    text = "".join(columns["text"].to_pylist())
    tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    offsets = (0, 22000, 44000, 66000)
    if offsets[-1] + contexts[-1] >= len(tokens):
        raise ValueError("WikiText-2 test input is too short for the selected windows")
    model = Model(args.model, 10, contexts[-1] + decode + 1)

    def cache_factory():
        return [qwen.KVCache() for _ in range(model.layers)]

    result = dict(
        checkpoint=args.model.name, device=mx.device_info()["device_name"],
        tensor_fraction_bits=10, reciprocal_fraction_bits=[16, 14],
        corpus_file_sha256=hashlib.sha256(args.test_parquet.read_bytes()).hexdigest(),
        corpus_token_offsets=offsets, tokens_scored_per_window_and_context=chunk,
        greedy_decode_steps=decode, corpus=[], generation=[],
    )

    def save():
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    for case in qwen.examples(tokenizer, list(contexts), True):
        record = dict(case=case[0], prompt_tokens=len(case[1]))
        for shift in (16, 14):
            model.norm_shift = shift
            record[f"q{shift}"] = qwen.run_case(model, cache_factory, case, chunk, decode, tokenizer)
        result["generation"].append(record)
        save()
        print("generation", *[record[k] for k in ("case", "prompt_tokens")],
              *(record[f"q{s}"]["expected_found"] for s in (16, 14)), flush=True)

    for offset in offsets:
        sample = tokens[offset:offset + contexts[-1] + 1]
        variants = []
        for shift in (16, 14):
            model.norm_shift = shift
            variants.append(score_contexts(model, cache_factory, sample, contexts, chunk))
        for context in contexts:
            baseline, candidate = (variant[context] for variant in variants)
            np.testing.assert_array_equal(baseline["labels"], candidate["labels"])
            delta = candidate["losses"] - baseline["losses"]
            record = dict(
                offset=offset, context_end=context, sample_count=chunk,
                q16_nll=float(np.mean(baseline["losses"], dtype=np.float64)),
                q14_nll=float(np.mean(candidate["losses"], dtype=np.float64)),
                q16_correct=int(np.count_nonzero(baseline["top1"] == baseline["labels"])),
                q14_correct=int(np.count_nonzero(candidate["top1"] == candidate["labels"])),
                same_top1=int(np.count_nonzero(baseline["top1"] == candidate["top1"])),
                mean_abs_nll_delta=float(np.mean(np.abs(delta), dtype=np.float64)),
            )
            if not math.isfinite(record["q16_nll"] + record["q14_nll"]):
                raise ValueError("non-finite next-token loss")
            result["corpus"].append(record)
            print("wikitext", record, flush=True)
        save()


if __name__ == "__main__":
    main()
