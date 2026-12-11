#!/usr/bin/env python3
"""Estimate Shout range-check layouts from a Qwen v16 CUDA selectors export."""

import argparse
import json
import struct
from collections import Counter
from pathlib import Path


def inventory(path):
    data = path.read_bytes()
    if data[:8] != b"QW16DIG2":
        raise ValueError("expected QW16DIG2")
    words = iter(word[0] for word in struct.iter_unpack("<Q", data[8:]))
    total = next(words)
    banks = [next(words) for _ in range(4)]
    regions, tokens, *_ = (next(words) for _ in range(7))
    widths = Counter()
    for _ in range(regions):
        kind, count, fields = (next(words) for _ in range(3))
        for _ in range(fields):
            bits, _ = next(words), next(words)
            columns = [tuple(next(words) for _ in range(3))
                       for _ in range((bits + 3) // 4)]
            if sum(column[0] + 1 for column in columns) != bits:
                raise ValueError("unexpected digit split")
            if bits:
                widths[kind, bits] += count
    numeric = sum(count * ((bits + 3) // 4) for (_, bits), count in widths.items())
    if numeric != sum(banks):
        raise ValueError("range-check rows do not match the header")
    return tokens, total - numeric, widths


def layout(widths, function_rows, digit_bits, separate):
    rows = Counter({4: function_rows})
    for bits, count in widths.items():
        full, tail = divmod(bits, digit_bits)
        if full:
            rows[digit_bits] += full * count
        if tail:
            lane_bits = 4 if separate and tail <= 4 else digit_bits
            rows[lane_bits] += count
    return {
        "rows": dict(sorted(rows.items())),
        "total_rows": sum(rows.values()),
        # One independently padded group per table width. This is not an Akita schedule.
        "padded_domain": sum(1 << ((count - 1).bit_length() + lane_bits)
                             for lane_bits, count in rows.items() if count),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selectors", type=Path)
    args = parser.parse_args()
    tokens, function_rows, inventory_widths = inventory(args.selectors)
    widths = Counter()
    for (_, bits), count in inventory_widths.items():
        widths[bits] += count

    # NativeKind::NormRows and NativeKind::NormEntries in the v16 export.
    norm_rows = sum(count for (kind, _), count in inventory_widths.items() if kind == 2)
    norm_count = inventory_widths[2, 51]
    if not norm_count or norm_count * 5 != norm_rows:
        raise ValueError("expected the Qwen3-0.6B normalization row layout")
    norm_entries = inventory_widths[3, 27] // 2
    if norm_entries * 2 != inventory_widths[3, 27] or not norm_entries:
        raise ValueError("expected two 27-bit normalization entry fields")

    variants = {}
    for shift in (None, 16, 20, 24):
        candidate = widths.copy()
        if shift:
            candidate[27] -= 2 * norm_entries
            candidate[shift] += norm_entries
            # A bounded reciprocal and the remainder/slack pair for its rounded division.
            # Epsilon 4,295 gives d >= 65, so the reciprocal is < 2^(shift + 10).
            candidate[shift + 10] += norm_count
            candidate[27] += 2 * norm_count
        variants["current" if shift is None else f"reciprocal_{shift}"] = {
            "nibbles": layout(candidate, function_rows, 4, False),
            "bytes": layout(candidate, function_rows, 8, False),
            "mixed": layout(candidate, function_rows, 8, True),
        }
    print(json.dumps({"tokens": tokens, "norm_rows": norm_count, "norm_entries": norm_entries,
                      "function_address_rows": function_rows, "variants": variants}, indent=2))


if __name__ == "__main__":
    main()
