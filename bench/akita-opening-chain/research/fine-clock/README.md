# Constant-input and table probe for a fractional clock

From here use Python 3.12 and NumPy 2.5.5 with the [gate slices summary](../../results/qwen-gates/heads.csv).

```sh
mkdir -p "$WORK"
python3 -B clock.py ../../results/qwen-gates/heads.csv "$WORK"
```

[I0421](../../../../research/intents/I0421-fine-clock.md) defines the integer policy. The table probe uses binary64 exp, log, logaddexp, exp2 and nearest via floor of x+0.5. This is a numerical replay. A production registration needs fixed table bytes with certified rounding or a specification that uses those bytes directly. No model load or inference is involved.

- [rates](../../results/fine-clock/rates.csv) has a row per value head. Within each model reuse results for identical coefficients. Test all 65536 Q10 central inputs and the two extreme inputs in each bin for shifts 0 through 6, counting a singleton once. The two exterior constant branches are checked at their adjacent inputs separately. `tiny` counts E<−29, `extra` counts E=3 products requiring the cap, `cap_diff` compares the saturation decisions with real rates. `abs` compares both rates after clipping to 16. `live` restricts to points with either rate below 13. `rel` restricts to both unsaturated with true increment at least 2⁻²⁰. Corresponding X positions are in Q10 units. Every right shift is carried out on integers. Binary scaling after multiplication is exact in binary64 for these products.
- [bias](../../results/fine-clock/bias.csv) compares repeated zero projection before learned bias. `true` uses the recorded bias, `grid` rounds this bias to Q10 and keeps the ideal rate. For p=8,12,16,20 round the clipped grid rate independently to p fractional bits. For p=59 run the fine clock including the normalized pair. `one` uses n=max(1,min(2²⁰,floor(1/true))) repeats. `long` uses 2²⁰. The reference retention uses the original bias and unbounded real decay. The rate-only retention exponentiates the candidate rate. The state retention starts at (0,32), uses the quantized endpoint mantissa and becomes zero when the elapsed integer exponent exceeds 12. Error columns are absolute and compared with reference. The long horizon can underflow in binary64.
- [summary](../../results/fine-clock/summary.csv) groups the bias probe over heads at equal weight. `gt01` counts absolute errors greater than 0.01. [Axiom output](../../results/fine-clock/axioms.log) covers the mathematical statements only.
