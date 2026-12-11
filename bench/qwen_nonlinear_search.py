#!/usr/bin/env python3
"""Search Qwen3 nonlinear precision jointly, using paired fixed-point inference.

Run with the Apple silicon environment documented in qwen_norm_precision.py:
    python bench/qwen_nonlinear_search.py CHECKPOINT CORPUS OUTPUT
    python bench/qwen_nonlinear_search.py CHECKPOINT CORPUS OUTPUT --refine

The Shout counts use the same four-bit selector model as the initial sweep.
The optional 127 cap changes the exponent values, not the modeled selector
layout. One signed int8 limb is possible with the cap if CUDA uses that layout.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path

import mlx.core as mx
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_precision_sweep import Model, Precision, evaluate, rows_saved, summarize


@dataclass(frozen=True)
class Setting(Precision):
    nearest: bool = False
    peak127: bool = False


class SearchModel(Model):
    def configure(self, precision):
        super().configure(precision)
        if precision.peak127:
            self.exp = mx.minimum(self.exp, 127)
            mx.eval(self.exp)

    def attention_output(self, q, k, v, mask):
        if not self.precision.nearest:
            return super().attention_output(q, k, v, mask)
        scores = qwen.dot(q, k, wide=True)
        maximum = mx.max(mx.where(mask, scores, -(1 << 62)), axis=-1, keepdims=True)
        shift = self.exp_shift + self.precision.exp_stride
        address = ((maximum - scores + (1 << (shift - 1))) >> shift)
        key = mx.clip(address, 0, self.exp.size - 1).astype(mx.int32)
        weights = mx.where(mask, self.exp[key], 0)
        return qwen.divide(qwen.dot(weights, v.transpose(0, 2, 1), wide=True),
                           mx.sum(weights.astype(mx.int64), axis=-1, keepdims=True))


def candidates():
    baseline = Setting()
    combined = Setting(norm=14, exp=8, exp_stride=4, rope=8, gate=8)
    result = {"baseline": baseline, "stride4": Setting(exp_stride=4), "combined": combined}
    for exp, stride in itertools.product((6, 7, 8, 9, 10, 11, 12), (2, 4, 5, 6)):
        if (exp, stride) != (12, 4):
            result[f"exp{exp}_stride{stride}"] = Setting(exp=exp, exp_stride=stride)
    for exp, stride in ((12, 4), (10, 5), (8, 4), (8, 6), (7, 5), (6, 6)):
        result[f"nearest_exp{exp}_stride{stride}"] = Setting(exp=exp, exp_stride=stride, nearest=True)
    for key, values in dict(norm=(10, 11, 12, 13), rope=(4, 5, 6, 7),
                            gate=(4, 5, 6, 7), exp=(6, 7, 9, 10, 12), exp_stride=(5, 6, 7)).items():
        for value in values:
            result[f"combined_{key}{value}"] = replace(combined, **{key: value})
    # Uniformly cover the joint space without an exhaustive Cartesian product.
    # Each level of every parameter occurs once per four rows of this design.
    generator = random.Random(48203)
    levels = [(10, 12, 14, 16), (7, 8, 9, 12), (3, 4, 5, 6), (4, 6, 8, 10),
              (4, 6, 8, 10), (False, False, True, True)]
    for block in range(6):
        columns = [generator.sample(values, len(values)) for values in levels]
        for j, (norm, exp, stride, rope, gate, nearest) in enumerate(zip(*columns, strict=True)):
            result[f"joint{4 * block + j:02}"] = Setting(
                norm=norm, exp=exp, exp_stride=stride, rope=rope, gate=gate, nearest=nearest,
            )
    unique = {}
    seen = set()
    for name, setting in result.items():
        if setting not in seen:
            unique[name] = setting
            seen.add(setting)
    return unique


def select(records, names, limit):
    def metrics(name):
        record = records[name]
        return (sum(record["rows_saved"]["4096"].values()), record["summary"]["delta_nll"],
                record["summary"]["delta_correct"])

    def frontier(pool):
        def dominates(a, b):
            x, y, z = metrics(a)
            p, q, r = metrics(b)
            return x >= p and y <= q and z >= r and (x, y, z) != (p, q, r)
        return [name for name in pool if not any(dominates(other, name) for other in pool)]

    def priority(name):
        gain, loss, correct = metrics(name)
        return gain, correct, -loss

    # Keep representatives at multiple accuracy budgets, plus both rounding methods.
    choices = []
    for max_loss in (0, .005, .015, .03, .06, .12):
        pool = [name for name in names if metrics(name)[1] <= max_loss and metrics(name)[2] >= -5]
        choices.extend(sorted(frontier(pool), key=priority, reverse=True)[:2])
    for nearest in (False, True):
        pool = [name for name in names if records[name]["precision"]["nearest"] == nearest
                and metrics(name)[1] <= .08 and metrics(name)[2] >= -6]
        choices.extend(sorted(frontier(pool), key=priority, reverse=True)[:3])
    choices.extend(sorted(names, key=lambda name: (metrics(name)[1], -metrics(name)[2]))[:2])
    return list(dict.fromkeys(choices))[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refine", action="store_true", help="append the Q7 gate, RoPE and int8-cap sweep")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    corpus = tokenizer.encode("".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()),
                              add_special_tokens=False, verbose=False)
    model = SearchModel(args.checkpoint, 4096 + 41)
    grid = candidates()
    model.configure(grid["baseline"])
    baseline_entries = model.exp.size
    result = dict(checkpoint=args.checkpoint.name, corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
                  device=mx.device_info()["device_name"], fixed_fraction_bits=model.bits,
                  screen={}, holdout={}, validation={}, generation={})

    def save():
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        temp.replace(args.output)

    def measure(stage, names, offsets, contexts):
        for name in names:
            precision = grid[name]
            model.configure(precision)
            windows = evaluate(model, corpus, offsets, contexts)
            records = result[stage]
            reference = records.get("baseline", {}).get("windows")
            totals = summarize(windows, reference)
            if reference:
                # In addition to the pooled metrics, retain paired scores by length.
                by_context = {size: summarize([w for w in windows if w["context"] == size],
                                              [w for w in reference if w["context"] == size])
                              for size in contexts}
            else:
                by_context = {size: summarize([w for w in windows if w["context"] == size])
                              for size in contexts}
            payload = dict(precision=vars(precision), windows=windows, summary=totals,
                           by_context=by_context, exponent_entries=model.exp.size,
                           rows_saved={str(size): rows_saved(model, precision, size, baseline_entries)
                                       for size in (512, 1024, 2048, 4096)},
                           gated_max_abs=int(model.observed_max.item()))
            all_scores = [totals, *by_context.values()]
            if any(not math.isfinite(score["nll"]) for score in all_scores):
                raise ValueError(f"Non-finite loss in {stage}/{name}")
            records[name] = payload
            save()
            print(stage, name, totals, flush=True)

    def generate(stage, names):
        cases = qwen.examples(tokenizer, [4096], True)[-2:]
        for name in names:
            model.configure(grid[name])
            records = result[stage][name] = []
            for case in cases:
                output = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                       case, 128, 40, tokenizer)
                records.append(output)
                save()
                print("generate", name, case[0], output["expected_found"], repr(output["text"]), flush=True)

    if args.refine:
        previous = json.loads(args.output.read_text())
        for key in ("checkpoint", "corpus_sha256", "fixed_fraction_bits"):
            if previous[key] != result[key]:
                raise ValueError(f"refinement reference mismatch: {key}")
        result = previous
        profiles = [(14, rope, gate) for rope, gate in itertools.product((4, 8), repeat=2)]
        profiles.extend(((10, 8, 8), (10, 4, 4)))
        names = []
        for (norm, rope, gate), peak127 in itertools.product(profiles, (False, True)):
            name = f"exp7_norm{norm}_rope{rope}_gate{gate}" + ("_peak127" if peak127 else "")
            grid[name] = Setting(norm=norm, exp=7, exp_stride=4, rope=rope, gate=gate, peak127=peak127)
            names.append(name)
        control = "exp7_norm14_rope8_gate8"
        result["refinement"] = {"baseline": result["holdout"]["baseline"]}
        if "combined_exp7" in result["holdout"]:
            result["refinement"][control] = result["holdout"]["combined_exp7"]
        else:
            measure("refinement", [control], (54000, 76000), (1024, 2048, 4096))
        measure("refinement", [name for name in names if name != control], (54000, 76000),
                (1024, 2048, 4096))
        ranked = result["refinement"]
        additional = select(ranked, [name for name in names if name != control], 3)
        cap = min((name for name in names if grid[name].peak127),
                  key=lambda name: (ranked[name]["summary"]["nll"], -ranked[name]["summary"]["correct"]))
        finalists = list(dict.fromkeys([*additional, cap]))
        result["refinement_validation"] = {"baseline": result["validation"]["baseline"]}
        if "combined_exp7" in result["validation"]:
            result["refinement_validation"][control] = result["validation"]["combined_exp7"]
        else:
            finalists.insert(0, control)
        measure("refinement_validation", finalists, (17000, 42000), (1024, 2048, 4096))
        result["refinement_generation"] = {}
        generate("refinement_generation", finalists)
        return

    controls = ["baseline", "stride4", "combined"]
    measure("screen", grid, (8000, 31000), (512, 1024))
    extra = select(result["screen"], [name for name in grid if name not in controls], 13)
    measure("holdout", controls + extra, (54000, 76000), (1024, 2048, 4096))
    finalists = select(result["holdout"], extra, 6)
    measure("validation", controls + finalists, (17000, 42000), (1024, 2048, 4096))

    generate("generation", controls + finalists)


if __name__ == "__main__":
    main()
