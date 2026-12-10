import os
import unittest
from fractions import Fraction
from math import floor
from pathlib import Path

import numpy as np

from qwen_block import Q, SILU_LIMIT, Witness, attention, block, load, rotary, silu


class BlockWitnessTests(unittest.TestCase):
    def test_signed_rounded_quotient_and_range(self):
        for divisor in (1, 3, 4, Q):
            values = np.arange(-2050, 2051, dtype=np.int64)
            w = Witness()
            output = w.divide("test", values, np.array(divisor), denominator_bound=Q)
            expected = [floor(Fraction(int(n), divisor) + Fraction(1, 2)) for n in values]
            np.testing.assert_array_equal(output, expected)
            rem = w.columns["test.remainder"]
            np.testing.assert_array_equal(2 * divisor * output + rem, 2 * values + divisor)
            np.testing.assert_array_equal(rem + w.columns["test.remainder_slack"],
                                          np.full_like(values, 2 * divisor - 1))

    def test_rope_rotates_opposite_halves_and_preserves_signed_remainders(self):
        w = Witness()
        x = np.array([[[8, -3, -5, 7]], [[-2, 1, 3, -5]]], dtype=np.int64)
        c = np.array([[[0, Q]], [[Q // 2, 0]]])
        s = np.array([[[Q, 0]], [[0, -Q]]])
        output = rotary(w, "rope", x, c, s)
        np.testing.assert_array_equal(output, [[[5, -3, 8, 7]], [[-1, -5, 2, -1]]])
        np.testing.assert_array_equal(w.columns["rope.remainder"][1, 0], [512, 512, 0, 512])
        self.assertEqual(len(w.lookups), 3)

    def test_attention_uses_causal_prefix_and_shared_key_value_head(self):
        q = np.array([[[1], [-1]], [[1], [-1]], [[2], [-2]]], dtype=np.int64)
        k = np.array([[[0]], [[1]], [[4]]], dtype=np.int64)
        v = np.array([[[8]], [[24]], [[-15]]], dtype=np.int64)
        w = Witness()
        out = attention(w, q, k, v, np.array([4, 2, 1, 0]), (1 << 24) * Q * Q)
        np.testing.assert_array_equal(out, [[8, 8], [19, 13], [-15, 11]])
        np.testing.assert_array_equal(w.columns["attention.max_index"], [[0, 1, 2], [0, 0, 0]])
        self.assertEqual(w.columns["attention.exp.address"].shape, (2, 6))

    def test_silu_lookup_uses_range_ends_and_affine_tails(self):
        w = Witness()
        values = np.array([-SILU_LIMIT - 4, -SILU_LIMIT, 0, SILU_LIMIT, SILU_LIMIT + 7])
        table = np.zeros(2 * SILU_LIMIT + 1, dtype=np.int64)
        table[-1] = SILU_LIMIT
        np.testing.assert_array_equal(silu(w, values, table), [0, 0, 0, SILU_LIMIT, SILU_LIMIT + 7])

    @unittest.skipUnless(os.getenv("QWEN3_CHECKPOINT"), "set QWEN3_CHECKPOINT for the real block run")
    def test_real_block_causal_prefix_and_lookup_witnesses(self):
        tokens = [151644, 8948, 198, 2308] + [198, 40, 572, 264, 1488, 13, 220] * 4
        cfg, weights, source = load(Path(os.environ["QWEN3_CHECKPOINT"]), 0, tokens)
        out4, w4, _ = block(cfg, weights, source[:4], np.arange(4))
        out32, w32, _ = block(cfg, weights, source, np.arange(len(tokens)))
        np.testing.assert_array_equal(out4, out32[:4])
        for key in ("rope.q.output", "rope.k.output", "attention.rounded_division.output"):
            np.testing.assert_array_equal(w4.columns[key], w32.columns[key][:4])
        for witness in (w4, w32):
            for name, size in witness.lookups.items():
                address = witness.columns[name + ".address"]
                self.assertTrue(np.all((address >= 0) & (address < size)), name)
            for name in ("rope.q", "rope.k"):
                remainder = witness.columns[name + ".remainder"]
                decoded = sum(witness.columns[f"{name}.remainder.digit{j}.address"] << (4 * j)
                              for j in range(3))
                np.testing.assert_array_equal(remainder, decoded)
            den = witness.columns["attention.denominator"]
            num = witness.columns["attention.numerator"]
            q = witness.columns["attention.rounded_division.output"]
            rem = witness.columns["attention.rounded_division.remainder"]
            np.testing.assert_array_equal(2 * num + den, 2 * den * q + rem)
            self.assertTrue(np.all((rem >= 0) & (rem < 2 * den)))


if __name__ == "__main__":
    unittest.main()
