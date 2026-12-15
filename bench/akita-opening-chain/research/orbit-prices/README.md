# Integer orbit prices

[Question and conventions](../../../../research/intents/I0301-orbit-prices.md) · [Observation](../../../../research/observations/O0120-orbit-prices.md)

Run with a Python interpreter containing NumPy and the local [Q10 integer tiles](../qwen-fold/trace.py) for all 28 layers. From the repository root run

    python3 -B bench/akita-opening-chain/research/orbit-prices/screen.py "$tiles" "$out"

The script checks the row order, ranges and digest. It reads only archived counts for the routed weights. No weights or source paths enter the output.

- inputs.csv records the dimensions, moments and number of candidates after dropping repeated k for the same S and cap. The magnitude bound for the routed source covers both ends of a signed 13-bit word.
- powers.csv uses cap=0 for the unrestricted ball. It gives the cumulative coefficient at k and at k−1. Entries with ok=0 use a search ceiling which already rules out the corresponding design. Integer slots in the generating function are wider than the count of all vectors in the finite box. Truncating after every squaring preserves all required coefficients. The cap-one coefficients are also checked against binomial counts.
- minimum.csv gives representatives of each comparison, with terms then aligned bytes breaking ties in logical bytes. L transposes before projection. R keeps output channels as rows. First and last use b=1 on L and R respectively, when feasible. Old uses the exact fixed-support choice of 31 distinct signed terms on 128 positions, marked by cap=−1. Ternary uses cap=1 and one requires a single draw. Aligned compares the sum of retained and two image lengths. Terms compares the direct product upper bound. These objectives ignore the cost of additional application contractions.
- shapes.csv gives the logical choice per orientation and S for unrestricted balls. The terminal three columns in this file and minimum.csv charge complete orbits from the moment bound. Fixed and projected use the linear image size of a single W16 digit on the indicated catalog geometry. No planner is invoked.
- masks.csv reports active orbits, failed terminal tests and peak energy bounds for each visited level. The file depth.csv totals the selected Q10 layouts. The map_bits column reserves one indicator per orbit and possible digit. The column low_B gives the corresponding full-plane Z size.

There is no basis for adding counts of algebraic operations to lengths, or for treating a sum of logical and reusable bytes as a memory peak. These files only describe the indicated projections.
