---
id: I0064
from: [I0037, I0051, I0062, I0063, F0051, F0076, F0080]
keywords: [challenge subring, 16-way selection, sparse shifts, digit overflow, public offset]
---

# Should we halve the challenge subring while retaining 16 choices?

Using U = X¹⁶ within D = 1,024 fits 4 groups of 16 choices in the 64 positions of each residue class. Give each shift a free sign, with 31 shifts of absolute value 1 and 10 of absolute value 2. The [existing proof](../Akita/Carrier.lean) covers invertibility at degree 64. For 256 blocks this reduces partial evaluation E by 256 × 64 × 2 × 22 = 720,896 digits per table. The number of shifts per original selected position rises from 31 to 41.

## Estimated digit overflow

Add the public value 36 to the [digit interval](../Akita/Selector.lean) and write each coefficient as z = 36 + a + 8b + 64c. Keeping each digit between −4 and 3 gives [−256,255]. The common correction cancels in the difference of 2 responses. The difference bound for an inner collision is 4 × 51 × 511 = 104,244. Both the inner matrix and opening must incorporate the known correction.

Let r = 6/5, u = (r + 1/r)/2, v = (r² + 1/r²)/2. At most 4 positions affect a fixed coefficient. At each position the sign averages for shifts of magnitudes 0, 1, 2 are respectively 1, u, v. Fill missing terms with 1. The product of 4 terms is at most the arithmetic mean of their fourth powers. Under uniform sampling over all position sets, the expected fourth power of each term is at most 1 + (31(u⁴−1) + 10(v⁴−1))/64. This argument over all position sets requires no independence between terms.

[Truncated sampling](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-challenges/src/sampler/stream.rs) uses 2¹²⁸ possibilities from the full set. Since all signs are used and the sign average is at least 1, it suffices to multiply only the excess above 1 by f = binom(64,31) binom(33,10) 2⁴¹ / 2¹²⁸. The bound μ per block is about 1.0845621. With 256 independent draws, 2 × 17 × 2,048 × 1,024 × μ²⁵⁶ / r²⁵⁶ is about 0.00040536, below 1/2,048. These estimates use hand calculations and rational arithmetic.

Together the response and partial evaluation save 47,906,816 digits across the current 17 tables. Given the extra signed additions, handling shifts of magnitude 2, public correction, and changes to shortness parameters, it is also worth considering changes to the input table structure while retaining the subring.
