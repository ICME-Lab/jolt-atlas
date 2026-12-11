#!/usr/bin/env python3
"""Screen Qwen3 proof-aware model variants and count their proposed Shout rows."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_precision_sweep import Precision, evaluate, summarize
from qwen_preferred_profile import FusedModel
from qwen_qk_shift import AttentionScales
from qwen_rounding_combinations import DeferredMlp, wide_dot
from qwen_shift_cost import digits
from qwen_sparse_attention_quality import saved_pairs


@dataclass(frozen=True)
class Variant:
    local: int = 8
    short: int = 0
    mlp: int | None = None
    q12: bool = False
    reciprocal: int = 0
    fused: bool = True


class Profiles(FusedModel):
    def configure_variant(self, variant, rankings):
        self.variant = variant
        self.defer = variant.mlp is not None
        self.windows = []
        for errors in rankings:
            scores = errors.reshape(self.groups, self.heads // self.groups).mean(axis=1)
            order = np.argsort(scores, kind="stable")
            group_windows = np.zeros(self.groups, dtype=np.int32)
            group_windows[order[:variant.local // 2]] = 1024
            group_windows[order[:variant.short // 2]] = 512
            self.windows.append(np.repeat(group_windows, 2).tolist())
        self.device_windows = [mx.array(row)[:, None, None] for row in self.windows]

    def attention_output(self, q, k, v, mask):
        layer = self.layer
        self.layer += 1
        if not self.variant.reciprocal and (not self.variant.local or k.shape[1] <= 512):
            return AttentionScales.attention_output(self, q, k, v, mask)
        window = self.device_windows[layer]
        keys = mx.arange(k.shape[1])
        queries = mx.arange(k.shape[1] - q.shape[1], k.shape[1])[:, None]
        visible = mask & ((window == 0) | (keys < self.sinks) | (keys >= queries - window + 1))
        shift = self.exp_shift + self.precision.exp_stride - self.query_shift - self.key_shift
        scores = qwen.dot(q, k, wide=True)
        maximum = mx.max(mx.where(visible, scores, -(1 << 62)), axis=-1, keepdims=True)
        address = mx.clip((maximum - scores) >> shift, 0, self.exp.size - 1).astype(mx.int32)
        weights = mx.where(visible, self.exp[address], 0)
        total = qwen.dot(weights, v.transpose(0, 2, 1), wide=True)
        denominator = mx.sum(weights.astype(mx.int64), axis=-1, keepdims=True)
        bits = self.variant.reciprocal
        if not bits:
            return qwen.divide(total, denominator)
        reciprocal = ((1 << bits) + (denominator >> 1)) // denominator
        return ((total * reciprocal + (1 << (bits - 1))) >> bits).astype(mx.int32)

    def norm(self, x, name):
        if not name.endswith((".q_norm", ".k_norm")):
            return super().norm(x, name)
        if not self.variant.q12 and self.variant.fused:
            return super().norm(x, name)
        wide = x.astype(mx.int64)
        width = x.shape[-1]
        square = mx.sum(wide * wide, axis=-1, keepdims=True)
        mean = (square // width) * 4096 + (square % width) * 4096 // width
        denominator = qwen.root(mean + (16 if self.variant.q12 else 1) * self.eps)
        reciprocal = (((self.scale * 64) << self.norm_shift) + denominator // 2) // denominator
        raw = wide * reciprocal * self.weights[name + ".weight"]
        if self.variant.fused:
            return raw
        shift = self.bits + self.norm_shift
        return ((raw + (1 << (shift - 1))) >> shift).astype(mx.int32)

    def rotary(self, x, offset):
        if self.variant.fused:
            return super().rotary(x, offset)
        return AttentionScales.rotary(self, x, offset)

    def linear(self, x, name):
        if self.variant.q12 and name.endswith((".q_proj", ".k_proj")):
            return qwen.dot(x[None], self.weights[name + ".weight"][None], 8)[0]
        if self.defer and name.endswith(".down_proj"):
            shift = self.variant.mlp
            weight = self.weights[name + ".weight"]
            if shift == 24:
                return ((wide_dot(x, weight) + (1 << 23)) >> 24).astype(mx.int32)
            return qwen.dot(x[None], weight[None], shift)[0]
        return super().linear(x, name)

    def gated_output(self, y, mlp):
        if not self.defer:
            return super().gated_output(y, mlp)
        raw = DeferredMlp.gated_output(self, y, mlp)
        shift = 24 - self.variant.mlp
        return ((raw + (1 << (shift - 1))) >> shift).astype(mx.int32) if shift else raw


def counts(variant, preferred, linear, shift, gated, heads, width):
    layer = shift["mlp"][0]
    bounds = {r["layer"]: r["signed_bits"] for r in gated if (r["norm"], r["gate"]) == (14, 4)}
    limbs = []
    for r in shift["mlp"]:
        if variant.mlp is None:
            break
        drop = 24 - variant.mlp
        bound = r["exact_gated_bound"]
        if drop:
            bound = (bound + (1 << (drop - 1))) >> drop
        limbs.append(next(n for n in range(1, 9) if bound <= 127 * ((1 << (8*n)) - 1) // 255))
    output = {}
    for row in preferred["first_layer_counts"]:
        tokens = row["tokens"]
        parts = row["cuts"].copy()
        parts["local_attention"] = 8 * (
            (variant.local - variant.short) * saved_pairs(tokens, 1024, 32)
            + variant.short * saved_pairs(tokens, 512, 32))
        if not variant.fused:
            parts["fused_norm_rope"] = 0
        if variant.q12:
            parts["q12_input"] = tokens * linear["rows_removed_per_token"]["q12_qk_outputs"]
        if variant.mlp == 24:
            parts["mlp"] = tokens * layer["move_up_and_gate_product_rows_removed_per_token"]
        elif variant.mlp is not None:
            g = variant.mlp
            delta = 24 - g
            new = (layer["exact_gated_bound"] + (1 << (delta - 1))) >> delta
            parts["mlp"] = tokens * (3072 * (4 + digits(bounds[1]) - digits(delta)
                                              - digits(new.bit_length()+1)) + 1024 * (3-digits(g)))
        if variant.reciprocal:
            shift_bits = variant.reciprocal
            remainder = digits((2*127*tokens - 1).bit_length())
            recip = digits(((1 << shift_bits)//127 + 1).bit_length())
            parts["reciprocal"] = tokens * heads * (width*(2*remainder-digits(shift_bits))-2*remainder-recip)
            # Retain the O intermediate range until its convexity-based
            # certificate has been rechecked for approximate division.
            parts["fused_o_residual"] = 0
        saved = sum(parts.values())
        output[tokens] = dict(saved=saved, percent=100*saved/row["baseline"], parts=parts)
    return dict(contexts=output, down_input_limbs_if_changed=limbs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "corpus", "data", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    paths = ("preferred-profile", "linear-range-cost", "shift-cost", "gated-output-search-bounds",
             "sparse-attention-quality")
    preferred, linear, shift, gated, sparse = [
        json.loads((args.data / f"qwen3-{name}.json").read_text()) for name in paths]
    digest = hashlib.sha256(args.corpus.read_bytes()).hexdigest()
    assert preferred["checkpoint"] == args.checkpoint.name and preferred["corpus_sha256"] == digest
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    corpus = tokenizer.encode("".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()),
                              add_special_tokens=False, verbose=False)
    model = Profiles(args.checkpoint, 4160)
    model.configure(Precision(norm=14, exp=7, exp_stride=4, rope=4, gate=4))
    model.exp = mx.minimum(model.exp, 127)
    model.query_shift, model.key_shift = 6, 2
    assert (model.heads, model.groups, model.width, model.gated_width) == (16, 8, 128, 3072)
    assert model.weights["model.norm.weight"].size == 1024
    rankings = np.asarray(sparse["calibration"]["relative_output_error"]["1024"])
    variants = {
        "preferred": Variant(),
        "full": Variant(local=0),
        "mixed_windows": Variant(short=4),
        "mixed_no_fusion": Variant(short=4, fused=False),
        "mlp_q8": Variant(mlp=8),
        "mlp_q4": Variant(mlp=4),
        "mixed_mlp_q8": Variant(short=4, mlp=8),
        "mixed_mlp_q4": Variant(short=4, mlp=4),
        "mixed_mlp_deferred": Variant(short=4, mlp=24),
        "q12": Variant(q12=True),
        "mixed_q12_mlp_q8": Variant(short=4, mlp=8, q12=True),
        "reciprocal32": Variant(reciprocal=32),
        "mixed_mlp_q8_reciprocal36": Variant(short=4, mlp=8, reciprocal=36),
    }
    costs = {n: counts(v, preferred, linear, shift, gated, model.heads, model.width)
             for n,v in variants.items()}
    result = dict(checkpoint=args.checkpoint.name, corpus_sha256=digest, device=mx.device_info()["device_name"],
                  references=[f"qwen3-{name}.json" for name in paths],
                  designs={k: asdict(v) for k,v in variants.items()}, projected_costs=costs, screen={},
                  holdout={"preferred": {k: preferred[k] for k in ("summary", "windows")}},
                  generation={"preferred": preferred["generation"]})
    baseline = preferred["windows"]

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(args.output)

    def measure(stage, name, offsets, contexts, control):
        model.configure_variant(variants[name], rankings)
        if name == "preferred":
            assert all(sorted(h for h, w in enumerate(row) if w) == sorted(expected)
                       for row, expected in zip(model.windows, preferred["local_heads"], strict=True))
        windows = evaluate(model, corpus, offsets, contexts)
        stats = summarize(windows, control)
        assert math.isfinite(stats["perplexity"])
        result[stage][name] = dict(summary=stats, windows=windows)
        if stage == "screen":
            result[stage][name]["head_windows"] = model.windows
        save()
        print(stage, name, stats, flush=True)

    # Use a single long screening prefix. The holdout uses disjoint text.
    for name in variants:
        control = result["screen"].get("preferred", {}).get("windows")
        measure("screen", name, (8000,), (1024, 2048, 3072), control)
    rank = lambda n: result["screen"][n]["summary"]["nll"]
    finalists = list(dict.fromkeys(("mixed_windows", "mlp_q8", "mixed_mlp_q8",
                                    min(("mlp_q4", "mixed_mlp_q4", "mixed_mlp_deferred"), key=rank),
                                    min(("q12", "mixed_q12_mlp_q8"), key=rank),
                                    min(("reciprocal32", "mixed_mlp_q8_reciprocal36"), key=rank))))
    for name in finalists:
        measure("holdout", name, (54000, 76000), (1024, 2048, 4096), baseline)

    rank = lambda n: result["holdout"][n]["summary"]["nll"]
    best = min(finalists, key=rank)
    fast = max(finalists, key=lambda n: costs[n]["contexts"][4096]["saved"])
    for name in dict.fromkeys(("mixed_windows", "mixed_mlp_q8", best, fast)):
        model.configure_variant(variants[name], rankings)
        result["generation"][name] = []
        for case in qwen.examples(tokenizer, [4096], True)[-2:]:
            record = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                   case, 128, 32, tokenizer)
            result["generation"][name].append(record)
            save()
            print("generation", name, case[0], record["expected_found"], flush=True)


if __name__ == "__main__":
    main()
