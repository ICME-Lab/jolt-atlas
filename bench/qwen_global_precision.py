#!/usr/bin/env python3
"""Compare Q10 and smaller fixed-point scales on Qwen3-0.6B.

Use the Apple silicon environment and WikiText-2 input of qwen_norm_precision.py.
Supply the prior nonlinear sweep to reuse its Q10 controls. The projection-only
run quantizes the seven projection matrices at the candidate fractional width
while retaining Q10 embeddings, gains, activations, and output logits.
"""

import argparse
import gc
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_precision_sweep import Model, Precision, evaluate, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("test_parquet", type=Path)
    parser.add_argument("reference", type=Path, help="qwen3-nonlinear-precision-sweep.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--projection-only", action="store_true",
                        help="lower projection weights while retaining Q10 activations")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    corpus = tokenizer.encode("".join(pq.read_table(args.test_parquet, columns=["text"])["text"].to_pylist()),
                              add_special_tokens=False, verbose=False)
    old = json.loads(args.reference.read_text())
    digest = hashlib.sha256(args.test_parquet.read_bytes()).hexdigest()
    for source in old.values():
        if source["checkpoint"] != args.checkpoint.name or source["corpus_sha256"] != digest:
            raise ValueError("the reference used a different checkpoint or corpus")
    previous = old["sweep"]
    data = dict(checkpoint=args.checkpoint.name, corpus_sha256=digest, device=mx.device_info()["device_name"],
                reference=args.reference.name,
                reference_windows=dict(screen=previous["variants"]["baseline"]["windows"],
                                       holdout=previous["holdout"]["baseline"]["windows"],
                                       coarse_holdout=old["refine"]["holdout"]["coarse_combined"]["windows"]),
                screen={}, holdout={}, generation={})

    def save():
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    def build(bits, projection_bits=None):
        return Model(args.checkpoint, 4096 + 41, tensor_bits=bits, projection_bits=projection_bits)

    def precision(bits, coarse=False):
        if not coarse:
            return Precision(rope=bits, gate=bits)
        return Precision(norm=14, exp=8, exp_stride=4, rope=min(bits, 8), gate=min(bits, 8))

    def measure(model, config, name, stage, offsets, contexts):
        model.configure(config)
        reference = data["reference_windows"][stage]
        windows = evaluate(model, corpus, offsets, contexts)
        summary = summarize(windows, reference)
        record = dict(fixed_fraction_bits=model.bits, projection_fraction_bits=model.projection_bits,
                      precision=asdict(config), windows=windows,
                      summary=summary, exp_shift=model.exp_shift,
                      exponent_entries=model.exp.size, gated_max_abs=int(model.observed_max.item()))
        if stage == "holdout" and name.endswith("_coarse"):
            record["versus_q10_coarse"] = summarize(windows, data["reference_windows"]["coarse_holdout"])
        data[stage][name] = record
        save()
        print(stage, name, summary, flush=True)

    if args.projection_only:
        for bits in (9, 8, 7, 6):
            model = build(10, bits)
            measure(model, precision(10), f"projection{bits}", "screen", (8000, 31000), (512, 1024))
            del model
            gc.collect()
            mx.clear_cache()
        model = build(10, 8)
        measure(model, precision(10), "projection8", "holdout", (54000, 76000), (1024, 2048, 4096))
        data["generation"]["projection8"] = []
        for case in qwen.examples(tokenizer, [4096], True)[-2:]:
            output = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                   case, 128, 32, tokenizer)
            data["generation"]["projection8"].append(output)
            save()
            print("generate projection8", case[0], output["expected_found"], repr(output["text"]), flush=True)
        return

    for bits in (9, 8, 7, 6, 5):
        model = build(bits)
        measure(model, precision(bits), f"q{bits}", "screen", (8000, 31000), (512, 1024))
        if bits in (9, 8, 7):
            measure(model, precision(bits, True), f"q{bits}_coarse", "screen", (8000, 31000), (512, 1024))
        del model
        gc.collect()
        mx.clear_cache()

    # Keep the natural four-bit lookup boundary as well as the next lower
    # scale that stays reasonably close in the screening pass.
    plain = ["q9", "q8"]
    lower = [name for name in ("q7", "q6", "q5")
             if data["screen"][name]["summary"]["delta_nll"] <= 0.12]
    if lower:
        plain.append(lower[-1])
    # Evaluate the main compression candidate jointly with the coarse profile.
    finalists = [*plain, "q8_coarse"]
    for name in finalists:
        bits = data["screen"][name]["fixed_fraction_bits"]
        model = build(bits)
        measure(model, precision(bits, name.endswith("_coarse")), name, "holdout",
                (54000, 76000), (1024, 2048, 4096))
        del model
        gc.collect()
        mx.clear_cache()

    # Q8 and the baseline expose the long-text behavior at the lookup boundary.
    cases = qwen.examples(tokenizer, [512, 2048, 4096], True)
    for name, bits in (("q10", 10), ("q8", 8)):
        model = build(bits)
        model.configure(precision(bits))
        data["generation"][name] = []
        for case in cases:
            output = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                   case, 128, 32, tokenizer)
            data["generation"][name].append(output)
            save()
            print("generate", name, case[0], output["expected_found"], repr(output["text"]), flush=True)
        del model
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
