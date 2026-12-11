#!/usr/bin/env python3
"""Measure integer SiLU symmetry, truncation and piecewise-linear LUT error."""
import json
import sys
from pathlib import Path

import numpy as np


def error_metrics(values, reference):
    error = np.abs(values - reference)
    return dict(max_ulp=int(error.max()), mean_ulp=float(error.mean()),
                different_inputs=int(np.count_nonzero(error)))


def audit(bits):
    scale = 1 << bits
    x = np.arange(-16 * scale, 16 * scale + 1, dtype=np.int64)
    magnitude = np.abs(x)
    baseline = np.floor(x / (1 + np.exp(-x / scale)) + 0.5).astype(np.int64)
    baseline[0], baseline[-1] = 0, 16 * scale

    positive = np.arange(16 * scale + 1, dtype=np.int64)
    tail = np.exp(-positive / scale)
    correction = -positive * tail / (1 + tail)
    rounded = np.floor(correction + 0.5).astype(np.int64)
    stop = int(np.flatnonzero(rounded)[-1]) + 1
    relu = np.maximum(x, 0)
    folded = relu + rounded[np.minimum(magnitude, stop)]
    np.testing.assert_array_equal(folded, baseline)

    methods = []
    for stride in (8, 16, 32, 64):
        knots = np.arange((stop + stride - 1) // stride + 1) * stride
        # Give the correction zero endpoints outside the live domain.
        real = np.where(knots < stop, correction[np.minimum(knots, stop)], 0.0)
        grid = np.minimum(magnitude, int(knots[-1]))
        index, low = np.divmod(grid, stride)
        sampled = relu + np.floor(real[index] + 0.5).astype(np.int64)
        # Interpolate knots stored with 8 extra fraction bits, then round once.
        fine = np.floor(real * 256 + 0.5).astype(np.int64)
        right = np.minimum(index + 1, len(knots) - 1)
        linear = relu + (fine[index] * (stride - low) + fine[right] * low + 128 * stride) // (256 * stride)
        methods.append(dict(stride=stride, knot_count=len(knots),
                            floor_address=error_metrics(sampled, baseline),
                            linear=error_metrics(linear, baseline)))
    return dict(fraction_bits=bits, raw_input_count=x.size, direct_entries=x.size,
                folded_entries=stop + 1, folded_address_bits=stop.bit_length(), methods=methods)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps([audit(bits) for bits in (10, 9, 8, 7, 6)], indent=2) + "\n")
