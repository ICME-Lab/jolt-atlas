#!/usr/bin/env python3
"""Evaluate moving attention score shifts to the Q/K RoPE outputs on Metal."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_precision_sweep import Model, Precision, evaluate, summarize


class AttentionScales(Model):
    def rotary(self, x, offset):
        extra = self.query_shift if x.shape[1] == self.heads else self.key_shift
        shift = self.precision.rope + extra
        lo, hi = mx.split(x.astype(mx.int64), 2, axis=-1)
        co, si = (table[offset:offset + len(x), None] for table in self.rope_tables)
        wide = mx.concatenate((lo * co - hi * si, hi * co + lo * si), axis=-1)
        return ((wide + (1 << (shift - 1))) >> shift).astype(mx.int32)

    def attention_output(self, q, k, v, mask):
        shift = self.exp_shift + self.precision.exp_stride - self.query_shift - self.key_shift
        scores = qwen.dot(q, k, wide=True)
        maximum = mx.max(mx.where(mask, scores, -(1 << 62)), axis=-1, keepdims=True)
        address = mx.clip((maximum - scores) >> shift, 0, self.exp.size - 1).astype(mx.int32)
        weights = mx.where(mask, self.exp[address], 0)
        return qwen.divide(qwen.dot(weights, v.transpose(0, 2, 1), wide=True),
                           mx.sum(weights.astype(mx.int64), axis=-1, keepdims=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("previous", type=Path, help="Q10 controls from the INT8 accuracy run")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    tokens = tokenizer.encode("".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()),
                              add_special_tokens=False, verbose=False)
    model = AttentionScales(args.checkpoint, 4160)
    assert model.heads != model.groups
    model.configure(Precision(norm=14, exp=7, exp_stride=4, rope=4, gate=4))
    model.exp = mx.minimum(model.exp, 127)
    previous = json.loads(args.previous.read_text())
    digest = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    assert previous["checkpoint"] == args.checkpoint.name and previous["corpus_sha256"] == digest
    result = dict(checkpoint=args.checkpoint.name, corpus_sha256=digest,
                  device=mx.device_info()["device_name"], reference=args.previous.name,
                  screen={}, holdout={}, generation={})

    def save():
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(args.output)

    def key(pair):
        return f"q{pair[0]}_k{pair[1]}"

    def assess(stage, pair, offsets, contexts):
        model.query_shift, model.key_shift = pair
        windows = evaluate(model, tokens, offsets, contexts)
        baseline = previous[stage]["q10"]["windows"]
        if pair == (0, 0):
            assert windows == baseline
        score = summarize(windows, baseline)
        result[stage][key(pair)] = dict(shifts=pair, summary=score, windows=windows)
        save()
        print(stage, key(pair), score, flush=True)

    groups = (
        ((0, 4), (2, 2), (4, 0)),
        ((2, 6), (4, 4), (6, 2)),
        ((4, 8), (6, 6), (8, 4)),
        ((8, 8),),
    )
    for pair in ((0, 0), *(p for group in groups for p in group)):
        assess("screen", pair, (8000, 31000), (512, 1024))
    finalists = [min(group, key=lambda p: result["screen"][key(p)]["summary"]["nll"]) for group in groups]
    for pair in finalists:
        assess("holdout", pair, (54000, 76000), (1024, 2048, 4096))
    # Evaluate generation for the strongest candidate and strongest candidate
    # among those that avoid at least two of the five score-gap digits.
    rank = lambda p: result["holdout"][key(p)]["summary"]["nll"]
    for pair in dict.fromkeys((min(finalists, key=rank), min(finalists[1:], key=rank))):
        model.query_shift, model.key_shift = pair
        result["generation"][key(pair)] = []
        for case in qwen.examples(tokenizer, [4096], True)[-2:]:
            got = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                case, 128, 32, tokenizer)
            result["generation"][key(pair)].append(got)
            save()
            print("generation", key(pair), case[0], got["expected_found"], flush=True)


if __name__ == "__main__":
    main()
