# Constructed integer paths for a recurrent head

Use Python 3.12 with NumPy 2.5.5. No checkpoint or corpus is required. Run in this directory with an empty output directory.

```sh
set -eu
mkdir -p "$WORK/carry-paths"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B paths.py "$WORK/carry-paths"
```

[paths.py](paths.py) tests one value coordinate in a 128-coordinate key space. It uses the integer update in [I0399](../../../../research/intents/I0399-delta-clock.md) with L=128, J=256 and W=12. Store the prefix Σ 2ⁿ s K U in 64-bit integers, using the exact shift on the read. The cumulative exponent is between zero and twelve, so nothing expires. The reference uses double precision with the same decay, keys, gate and values. The read query is the current normalized key. This is an operator experiment, without the token embedding, projections, other decoder layers or autoregressive feedback.

- plain uses no feedback. floor adds the lower endpoint of [I0415](../../../../research/intents/I0415-clock-carry.md) shifted by the exponent jump. mid uses that interval's midpoint. sign multiplies the midpoint by the sign of consecutive key alignment, with a positive choice on a zero dot product. reset omits the midpoint if the dot product is negative. project uses [I0416](../../../../research/intents/I0416-carry-alignment.md).
- The first eleven paths check weak writes, reversal, orthogonality, inactive and saturated gates, clock changes, nonunit keys and a negative tie. The rest use a rotating vector, a Gaussian random walk and independent Gaussian vectors. Truncate the normalized real vectors toward zero at integer radius 128. They need not have unit norm. The integer gate denominator is 256. Use seed 415, mantissa 32 for constant decay, and the explicit clock arrays in the script for the other cases.
- [Results](../../results/carry-paths/results.csv) are in value-code units. peak and state_rms measure Euclidean error. output_rms compares integer reads to real unrounded reads. y_changed counts changes against double precision rounded by floor after adding a half. Values near a half can be sensitive to floating-point differences. allowance is the final scalar error bound. identity is the largest norm of the transport identity discrepancy and shortfall the largest observed positive violation of the state error bound, floored at zero. [Checkpoints](../../results/carry-paths/checkpoints.csv) include ten intermediate lengths per path and rule.

In these constructed paths the one-channel updates and outputs have magnitude at most 4096. Integer safety also follows from the stated clock and input assumptions with the [causal lift](../../../../research/intents/I0415-clock-carry.md). The largest prefix scale is 2¹⁸, and every normalized prefix norm is at most 5760√4096. Even bounding the absolute sum in a read by Cauchy–Schwarz, multiplying by the aligned clock and gate fits signed 64-bit integers. These forward checks do not establish modular soundness outside the specified conditions.
