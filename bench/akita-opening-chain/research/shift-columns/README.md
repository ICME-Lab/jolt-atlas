# Checking a simultaneous digit shift

See [I0309](../../../../research/intents/I0309-shift-columns.md) and [O0122](../../../../research/observations/O0122-shift-columns.md). Use the Akita checkout, Q10 artifacts and Rust toolchain specified in [the head image comparison](../head-images/README.md). Use a fresh WORK directory and a Python environment with NumPy. From this directory run

```sh
PYTHON=python3 bash run.sh "$AKITA" "$Q10" "$WORK" "$WORK/out"
```

The [driver](run.sh) reuses the packed trace recipe, changing only the searched inner basis range to 16 through 16. The separate validated catalog and trusted artifact checks use the same original policy. The [calculation](screen.py) needs assertions enabled. No remote service, device timing or original Maverick weights are needed.

## Integer checks

Use a matrix in output-by-input order. Verify the Q10 head by its active weight hash and the 196 matrices by shape, range and ordered hash. Combine Q, K and V, and combine gate and up, only as matrix panels. Use separate O and down panels. A field read uses independent components of absolute value at most (p−1)/2 with p=2⁶⁴−59. The two-component layout charges both components. A known head row uses 505680 for Q10 or 2047 for the unrounded comparison.

- `replay.csv` is a direct integer reconstruction on the earlier large-gap example. The ordered score hash must agree after convolution and recomposition.
- `census.csv` records eleven common positive odd radices. For each balanced digit degree count the absolute mass of each row from its exact histogram. The histogram products use binary64 for integer operands and nonnegative partial sums below 2⁵³. Cross-check the chosen radix with signed digit arrays. Compute each row's best interval sum by the recurrence in I0308. Check all 480 cases with one to four degrees of mass zero, one or two and slots one through four at e=d against direct unit partitioning.
- In that file d is a bound-derived depth and e the number of input digits. Peak is the largest absolute digit mass over rows. Deep counts rows using the top degree. Copies and max_k report the required total and peak copy counts. Split counts rows that need more than one. Ideal uses actual depths ignoring capacity. Slots includes optimal intervals before packing. Uniform charges every row the layer's peak copies at full d+e−1. Mass_slots takes the ceiling after aggregating the entire layer.
- `bounds.csv` includes parity ranks before and after decoding. Group D/R rows at D=1024. Upper_rank counts the sum of their depths. Saturated counts groups reaching both this upper bound and full row rank modulo two. These hypothetical local groups are separate from the selected catalog's own D. The rank estimate is a lower bound over the rationals. The decoder and admissibility of the products modulo an actual proof field are independent questions.

## Shape and moment checks

- In `moment.csv`, Wh covers one vocabulary matrix, Wgr and Wur cover one input branch per expert, Wdr one output branch per expert. Use only the [archived integers](../../results/low-bit-operators/widths.csv). For every positive magnitude x≤4096 upper bound its sum of absolute balanced digits f(x) by (bias+num·x^power)/den. Minimize the resulting bound using the count of nonzeros and the first or second moment. The search contains a constant and power-of-two reciprocal slopes. Bound the row copies from above using ⌈m/N⌉≤(m+N−1)/N for integer mass m. Bound the total slot count from below using one unit per nonzero. Retain cases with e≥d. These are bounds on the interval representation across whole families.
- `catalog.csv` uses a power of two R for the radix axis and pads each matrix's row count to a power of two. Keep every layer in a separate polynomial, or join them all with the layer index padded to a power of two. The vocabulary comparison has 1 or 24 independent slots. One model evaluation has two components. Wgr-one includes both gate and up for one expert at the uniform envelope. Wdr-one uses one down matrix. Charge the largest per-row copy count across the family. Use all columns even if some would need no contribution. The image assumes the same A and exact positions across repeated instances. A block with unrelated layer inputs is charged for each separately.
- `source_B` denotes padded i16 bytes in the output polynomial. `W_B` charges i16 bytes for the original matrix. `image_B` stores the base images under the stated assumptions. `disclose_B` transmits every resulting inner image for the whole configuration. Remaining names follow [the isolated catalog](../head-images/README.md). No cost for the opening of the base images, authentication of input data or application arithmetic is included in that isolated catalog.
