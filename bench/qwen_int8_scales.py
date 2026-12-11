#!/usr/bin/env python3
"""Compare INT8 projection scales with the compact Q10 Qwen3 model on Metal.

Pass the local Qwen3-0.6B checkpoint, the WikiText-2 test parquet, and an
output JSON path. Repeat with --balance to add channel balancing, fixed
non-power-of-two scales, and per-token power-of-two activation scales.
"""

import argparse
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import qwen_fixed as qwen
from qwen_precision_sweep import Model, Precision, evaluate, summarize


@dataclass(frozen=True)
class Scale:
    mode: str
    percentile: float = 100
    shift: int = 16
    mlp_only: bool = False
    balance: float = 0.0


class Projections(Model):
    def __init__(self, checkpoint):
        super().__init__(checkpoint, 4160)
        profile = Precision(norm=14, exp=7, exp_stride=4, rope=4, gate=4)
        self.configure(profile)
        self.exp = mx.minimum(self.exp, 127)
        raw = mx.load(str(checkpoint / "model.safetensors"))
        self.raw = {name.removesuffix(".weight"): value
                    for name, value in raw.items() if name.endswith("_proj.weight")}
        self.calibration = None
        self.set_scale(Scale("q10"))

    def set_scale(self, scale):
        self.scale_config = scale
        self.parameters = {}
        self.clips = {}
        self.coefficients = {}

    def coefficient(self, weight_scale, input_step, output_bits):
        ratio = weight_scale * (input_step * 2.0 ** (output_bits - self.bits))
        return mx.floor(ratio * (1 << self.scale_config.shift) + 0.5).astype(mx.int64)

    def project(self, x, name, output_bits):
        if name not in self.raw:
            return qwen.dot(x[None], self.weights[name + ".weight"][None], self.bits)[0]
        if self.calibration is not None:
            # Take the same regularly spaced token rows for every projection.
            sample = np.abs(np.array(x[::4], dtype=np.int32)).ravel()
            self.calibration.setdefault(name, []).append(sample.reshape(-1, x.shape[-1]))
        config = self.scale_config
        if config.mode == "q10" or (config.mlp_only and ".mlp." not in name):
            shift = self.bits + self.projection_bits - output_bits
            return qwen.dot(x[None], self.weights[name + ".weight"][None], shift)[0]

        if name not in self.parameters:
            weight = self.raw[name].astype(mx.float32)
            channel_shift = None
            thresholds = self.thresholds
            if config.balance:
                exponents, thresholds = self.balanced[config.balance]
                channel_shift = mx.array(exponents[name])
                weight = weight * mx.power(mx.array(2.0), channel_shift)
            scale = mx.maximum(mx.max(mx.abs(weight), axis=1) / 127, 2.0 ** -24)
            input_step = 1
            if config.mode in ("pot", "dyadic", "static_linear"):
                peak = thresholds[name][str(config.percentile)]
                if config.mode == "static_linear":
                    input_step = max(1, math.ceil(peak))
                else:
                    input_step = 1 << max(0, math.ceil(math.log2(max(1, peak) / 127)))
            if config.mode == "pot":
                exponent = mx.ceil(mx.log2(scale)).astype(mx.int32)
                scale = mx.power(mx.array(2.0), exponent)
                shift = -(exponent + (input_step.bit_length() - 1) + output_bits - self.bits)
                coefficient = None
                self.coefficients[name] = dict(input_step=input_step,
                                                min_shift=int(mx.min(shift).item()),
                                                max_shift=int(mx.max(shift).item()))
            else:
                shift = config.shift
                ratio_input_step = input_step / 127 if config.mode in ("dynamic", "static_linear") else input_step
                coefficient = self.coefficient(scale, ratio_input_step, output_bits)
                self.coefficients[name] = dict(input_step=input_step, min_shift=shift, max_shift=shift,
                                                zero_coefficients=int(mx.sum(coefficient == 0).item()),
                                                max_coefficient=int(mx.max(coefficient).item()))
            packed = mx.clip(mx.floor(weight / scale[:, None] + 0.5), -127, 127).astype(mx.int8)
            mx.eval(packed)
            self.parameters[name] = packed, input_step, coefficient, shift, channel_shift

        weight, step, coefficient, shift, channel_shift = self.parameters[name]
        if config.mode == "w8":
            accum = qwen.dot(x[None], weight[None], wide=True)[0]
        else:
            if config.mode == "dynamic":
                peak = mx.maximum(mx.max(mx.abs(x), axis=1, keepdims=True), 1)
                quantized = qwen.divide(x.astype(mx.int64) * 127, peak.astype(mx.int64))
            elif config.mode == "static_linear":
                divisor = mx.full((x.shape[0], 1), step, dtype=mx.int64)
                quantized = qwen.divide(x.astype(mx.int64) * 127, divisor)
            elif config.mode == "dynamic_pot":
                peak = mx.max(mx.abs(x.astype(mx.int64)), axis=1, keepdims=True)
                limits = mx.left_shift(mx.array(127, dtype=mx.int64), mx.arange(25))
                exponent = mx.sum(peak > limits, axis=1, keepdims=True).astype(mx.int32)
                quantized = rounded_shift(x.astype(mx.int64), exponent)
            else:
                bits = step.bit_length() - 1
                if channel_shift is None:
                    quantized = (x + step // 2) >> bits
                else:
                    quantized = rounded_shift(x.astype(mx.int64), channel_shift + bits)
            if config.mode in ("pot", "dyadic", "static_linear"):
                previous, count = self.clips.get(name, (0, 0))
                clipped = mx.sum((mx.abs(quantized) > 127).astype(mx.int64))
                self.clips[name] = previous + clipped, count + x.size
            quantized = mx.clip(quantized, -127, 127).astype(mx.int8)
            accum = int8_dot(quantized, weight)
            if config.mode == "dynamic":
                accum = accum * peak
            elif config.mode == "dynamic_pot":
                shift = shift - exponent
        numerator = accum if coefficient is None else accum * coefficient
        return rounded_shift(numerator, shift).astype(mx.int32)

    def linear(self, x, name):
        return self.project(x, name, self.bits)

    def gated_output(self, y, mlp):
        bits = self.precision.gate
        gate = self.project(y, mlp + "gate_proj", bits)
        limit = 16 << bits
        address = mx.clip(gate, -limit, limit) + limit
        activation = mx.where(gate <= -limit, 0, mx.where(gate >= limit, gate, self.gate_table[address]))
        up = self.linear(y, mlp + "up_proj")
        return ((activation.astype(mx.int64) * up + (1 << (bits - 1))) >> bits).astype(mx.int32)


def rounded_shift(numerator, shift):
    right = mx.maximum(shift, 0)
    half = mx.left_shift(mx.array(1, dtype=mx.int64), mx.maximum(right - 1, 0))
    rounded = (numerator + mx.where(right == 0, 0, half)) >> right
    return rounded << mx.maximum(-shift, 0)


def balance_channels(model, strengths, percentiles):
    models = {strength: ({}, {}) for strength in strengths}
    for name, chunks in model.calibration.items():
        samples = np.concatenate(chunks)
        activation_max = np.maximum(samples.max(axis=0) / model.scale, 2.0 ** -14)
        weight_max = np.maximum(np.array(mx.max(mx.abs(model.raw[name]), axis=0).astype(mx.float32)),
                                2.0 ** -14)
        for strength, (channels, thresholds) in models.items():
            exponents = strength * np.log2(activation_max) - (1 - strength) * np.log2(weight_max)
            powers = np.rint(exponents - np.median(exponents)).astype(np.int32)
            # Recenter by a common scale and bound the left/right shifts.
            powers = np.clip(powers, -16, 16)
            balanced = np.ldexp(samples.astype(np.float32), -powers)
            channels[name] = powers
            thresholds[name] = dict(zip(map(str, percentiles),
                                        np.percentile(balanced, percentiles).tolist(), strict=True))
    return models


def int8_dot(a, b):
    # Each partial absolute sum is at most 1024 * 127**2 < 2**24.
    # FP32 represents every integer in that interval exactly. Keep the sum of
    # partials in int64 and compare against the integer Metal kernel at startup.
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    result = 0
    for start in range(0, a.shape[1], 1024):
        part = slice(start, start + 1024)
        result = result + (a[:, part] @ b[:, part].T).astype(mx.int64)
    return result


def check_dot():
    rng = np.random.default_rng(473)
    for rows, width in ((1, 1024), (128, 3072)):
        a = rng.integers(-127, 128, size=(rows, width), dtype=np.int8)
        b = rng.integers(-127, 128, size=(19, width), dtype=np.int8)
        a[0] = 127
        b[0] = 127
        a, b = mx.array(a), mx.array(b)
        np.testing.assert_array_equal(np.array(int8_dot(a, b)),
                                      np.array(qwen.dot(a[None], b[None], wide=True)[0]))


def encode_results(result):
    data = json.dumps(result, indent=2, ensure_ascii=False)
    # Keep each calibrated channel vector on one line in the checked-in artifact.
    return re.sub(r'("channel_shifts": \[)\s+([-0-9,\s]+?)\s+(\])',
                  lambda match: match[1] + " ".join(match[2].split()) + match[3], data) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--balance", action="store_true", help="extend an existing run with channel balancing")
    parser.add_argument("--generate", nargs="+", help="evaluate long prompts for saved configurations")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    check_dot()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    tokens = tokenizer.encode("".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist()),
                              add_special_tokens=False, verbose=False)
    model = Projections(args.checkpoint)
    percentiles = (99.0, 99.9, 99.99, 100.0)
    calibration_offsets = (0, 20000, 40000, 66000)
    result = dict(checkpoint=args.checkpoint.name, device=mx.device_info()["device_name"],
                  corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
                  calibration_offsets=calibration_offsets, calibration_context=512,
                  profile=asdict(model.precision) | {"maximum_exp_weight": 127},
                  screen={}, holdout={}, generation={})
    if args.balance or args.generate:
        previous = json.loads(args.output.read_text())
        for key in ("checkpoint", "corpus_sha256", "profile"):
            if previous[key] != result[key]:
                raise ValueError(f"existing run has a different {key}")
        result = previous

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(encode_results(result))
        temporary.replace(args.output)

    def generate(name, config):
        model.set_scale(config)
        result["generation"][name] = []
        for case in qwen.examples(tokenizer, [4096], True)[-2:]:
            record = qwen.run_case(model, lambda: [qwen.KVCache() for _ in range(model.layers)],
                                   case, 128, 32, tokenizer)
            result["generation"][name].append(record)
            save()
            print("generation", name, case[0], record["expected_found"], flush=True)

    if args.generate:
        model.thresholds = result["activation_thresholds_q10"]
        model.balanced = {
            float(strength): (
                {name: np.asarray(data["channel_shifts"], dtype=np.int32) for name, data in rows.items()},
                {name: data["thresholds_q10"] for name, data in rows.items()},
            )
            for strength, rows in result.get("balance_calibration", {}).items()
        }
        for name in args.generate:
            generate(name, Scale(**result["screen"][name]["config"]))
        return

    model.calibration = {}
    for offset in calibration_offsets:
        evaluate(model, tokens, (offset,), (512,))
    model.thresholds = {name: dict(zip(map(str, percentiles),
                                      np.percentile(np.concatenate(samples), percentiles).tolist(), strict=True))
                        for name, samples in model.calibration.items()}
    assert len(model.thresholds) == 7 * model.layers
    if args.balance:
        model.balanced = balance_channels(model, (0.5, 0.75), percentiles)
        result["balance_calibration"] = {
            str(strength): {name: dict(channel_shifts=exponents[name].tolist(), thresholds_q10=limits)
                            for name, limits in thresholds.items()}
            for strength, (exponents, thresholds) in model.balanced.items()
        }
    model.calibration = None
    result["activation_thresholds_q10"] = model.thresholds
    save()
    print("calibrated", len(model.thresholds), "projections", flush=True)

    variants = {
        "q10": Scale("q10"),
        "w8_only": Scale("w8", shift=24),
        "dynamic_token": Scale("dynamic", shift=27),
        "pot_max": Scale("pot", 100.0),
        "pot_p999": Scale("pot", 99.9),
        "dyadic16_p9999": Scale("dyadic", 99.99),
        "dyadic16_p999": Scale("dyadic", 99.9),
        "dyadic16_p99": Scale("dyadic", 99.0),
        "dyadic12_p999": Scale("dyadic", 99.9, 12),
        "dyadic8_p999": Scale("dyadic", 99.9, 8),
        "mlp_dyadic16_p999": Scale("dyadic", 99.9, 16, True),
    }

    if args.balance:
        variants = {
            "dynamic_pow2": Scale("dynamic_pot", shift=24),
            "static_linear_max": Scale("static_linear", 100.0, 18),
            "static_linear_p9999": Scale("static_linear", 99.99, 18),
            "balanced50_p9999": Scale("dyadic", 99.99, balance=0.5),
            "balanced50_p999": Scale("dyadic", 99.9, balance=0.5),
            "balanced75_p999": Scale("dyadic", 99.9, balance=0.75),
            "balanced75_max": Scale("dyadic", 100.0, balance=0.75),
            "balanced75_p999_shift8": Scale("dyadic", 99.9, 8, balance=0.75),
            "balanced75_p999_shift12": Scale("dyadic", 99.9, 12, balance=0.75),
        }

    def measure(stage, name, offsets, contexts):
        started = time.monotonic()
        model.set_scale(variants[name])
        windows = evaluate(model, tokens, offsets, contexts)
        base = result[stage].get("q10")
        scores = summarize(windows, base["windows"] if base else None)
        clips = {key: [int(value.item()), count] for key, (value, count) in model.clips.items()}
        result[stage][name] = dict(config=asdict(variants[name]), summary=scores, windows=windows,
                                  clip_counts=clips, coefficients=model.coefficients,
                                  seconds=time.monotonic() - started)
        save()
        print(stage, name, scores, "seconds", round(time.monotonic() - started, 1), flush=True)

    for name in variants:
        measure("screen", name, (8000, 31000), (512, 1024))

    order = lambda name: result["screen"][name]["summary"]["nll"]
    if args.balance:
        finalists = list(dict.fromkeys(("dynamic_pow2",
                         min((name for name in variants if name.startswith(("balanced", "static"))), key=order),
                         min((name for name in variants if "shift" in name), key=order))))
    else:
        best_static = min((name for name in variants if name.startswith(("pot", "dyadic"))), key=order)
        finalists = ("q10", "dynamic_token", best_static, "dyadic8_p999", "mlp_dyadic16_p999")
    for name in finalists:
        measure("holdout", name, (54000, 76000), (1024, 2048, 4096))

    generation_candidates = [name for name in finalists if name not in ("q10", "dynamic_token")]
    if args.balance:
        variants["dynamic_token"] = Scale("dynamic", shift=27)
        generation_candidates.append("dynamic_token")
    chosen = min(generation_candidates, key=lambda name: result["holdout"][name]["summary"]["nll"])
    for name in ((chosen,) if args.balance else ("q10", chosen)):
        generate(name, variants[name])


if __name__ == "__main__":
    main()
