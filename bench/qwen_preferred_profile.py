#!/usr/bin/env python3
"""Audit the combined Qwen3 profile and test fused RMSNorm/RoPE with sparse attention."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_precision_sweep import Precision, evaluate, summarize
from qwen_sparse_attention_quality import Mask, SparseModel


class FusedModel(SparseModel):
    def norm(self, x, name):
        if not name.endswith((".q_norm", ".k_norm")):
            return super().norm(x, name)
        wide = x.astype(mx.int64)
        width = x.shape[-1]
        square = mx.sum(wide * wide, axis=-1, keepdims=True)
        mean = (square // width) * 4096 + (square % width) * 4096 // width
        denominator = qwen.root(mean + self.eps)
        numerator = (self.scale * 64) << self.norm_shift
        reciprocal = (numerator + denominator // 2) // denominator
        return wide * reciprocal * self.weights[name + ".weight"]

    def rotary(self, x, offset):
        extra = self.query_shift if x.shape[1] == self.heads else self.key_shift
        shift = self.bits + self.norm_shift + self.precision.rope + extra
        lo, hi = mx.split(x, 2, axis=-1)
        co, si = (table[offset:offset + len(x), None] for table in self.rope_tables)
        wide = mx.concatenate((lo * co - hi * si, hi * co + lo * si), axis=-1)
        return ((wide + (1 << (shift - 1))) >> shift).astype(mx.int32)


def count_rows(variants, sparse, fused, linear):
    assert variants["checkpoint"] == sparse["checkpoint"] == fused["checkpoint"] == linear["checkpoint"]
    assert all(row["below_existing_range"] for row in linear["bounds"])
    output = []
    for tokens, row in variants["structural_counts"]["exact_ranges_q6_k2"].items():
        joined = [r for r in fused["results"] if str(r["tokens"]) == tokens and r["profile"] == "q6_k2"]
        assert len(joined) == 28 and all(r["inside_signed_24"] and r["within_field_margin"] for r in joined)
        first_layer, = (r["saved"] for r in joined if r["layer"] == 1)
        extra_o = int(tokens) * linear["rows_removed_per_token"]["fuse_o_residual"]
        extra_sparse = sparse["structural_counts"]["grouped_8_w1024"][tokens]["omitted_pair_digits"]
        # Attention only changes pair counts. The RoPE fusion estimate is
        # already net of the exact Q/K range reductions in the starting profile.
        cuts = dict(previous_range_and_qk=row["saved_layer1"], local_attention=extra_sparse,
                    fused_norm_rope=first_layer, fused_o_residual=extra_o)
        baseline = row["baseline_layer1"]
        saved = sum(cuts.values())
        output.append(dict(tokens=int(tokens), baseline=baseline, cuts=cuts, saved=saved,
                           remaining=baseline-saved, percent_saved=100*saved/baseline))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "corpus", "sparse", "variants", "fused", "linear", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    sparse, variants, fused, linear = [json.loads(p.read_text()) for p in
                                       (args.sparse, args.variants, args.fused, args.linear)]
    digest = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    assert sparse["checkpoint"] == args.checkpoint.name and sparse["corpus_sha256"] == digest
    control = sparse["holdout"]["grouped_8_w1024"]["windows"]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    corpus = tokenizer.encode("".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()),
                              add_special_tokens=False, verbose=False)
    model = FusedModel(args.checkpoint, 4160)
    model.configure(Precision(norm=14, exp=7, exp_stride=4, rope=4, gate=4))
    model.exp = mx.minimum(model.exp, 127)
    model.query_shift, model.key_shift = 6, 2
    rankings = {int(w): np.asarray(rows) for w, rows in sparse["calibration"]["relative_output_error"].items()}
    model.configure_mask(Mask(1024, 8, "groups"), rankings)
    assert model.local == sparse["holdout"]["grouped_8_w1024"]["local_heads"]
    result = dict(checkpoint=args.checkpoint.name, corpus_sha256=digest, reference=args.sparse.name,
                  device=mx.device_info()["device_name"], local_heads=model.local,
                  first_layer_counts=count_rows(variants, sparse, fused, linear),
                  baseline=summarize(control), generation=[])

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.output)

    save()
    print("structural counts", [(r["tokens"], r["saved"], r["percent_saved"])
                                for r in result["first_layer_counts"]], flush=True)
    windows = evaluate(model, corpus, (54000, 76000), (1024, 2048, 4096))
    result["windows"] = windows
    result["summary"] = summarize(windows, control)
    save()
    print("combined quality", result["summary"], flush=True)
    for case in qwen.examples(tokenizer, [4096], True)[-2:]:
        record = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                               case, 128, 32, tokenizer)
        result["generation"].append(record)
        save()
        print("generation", case[0], record["expected_found"], flush=True)


if __name__ == "__main__":
    main()
