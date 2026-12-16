---
id: O0186
from: [I0051, I0296, I0443, I0460, I0468, F1749, F2071, F3198, F3200, F3202, F3203, E03329, E03330, E03331, E03332, E03335]
keywords: [Akita, weak certificate, signed roots, fold response, coefficient packing, secondary prime, parity, v16]
---

# A 32-bit division fits the weak response bound in all twelve signed catalogs

Reopened the two-group catalogs of the [projected SwiGLU study](../../bench/akita-opening-chain/research/swiglu-proof/README.md), crossing early exponents 23–25, virtual or activation and histogram exponents 20 or 21. The [24 root profiles](../../bench/akita-opening-chain/results/weak-division/profiles.csv) match both archived geometry tables. This is a read of actual parameters and a computation of conservative bounds. Those proofs did not use a new division rule.

The ambient dimensions range from 256 to 2048. Carrier 64 uses 31 signed ones and 10 signed twos. Carrier 128 uses 31 signed ones. The maximum difference ℓ₁ bounds are 102 and 62. Each audited root uses one chunk. The maximum recomposed difference bound is (1+512)(2¹⁸−1)=134479359, using the full balanced response alphabet rather than honest maxima. For P=2⁶⁴−59 take both maxima simultaneously.

The [prime search](../../bench/akita-opening-chain/results/weak-division/divisors.csv) uses exact trial division and tests a square root of −1. For two unsigned 16-bit digits, stride 65531 gives q=4294639621, about 76.293 ppm below 2³². The largest integral u with (102u+134479359)q<P is 40792310. The corresponding single-digit prime below 2¹⁶ is 65437. Both primes exceed 102². The smaller 1021 and 4093 pass the signed difference criterion only. Results for a different commitment profile must use its own bounds and packing.

For comparison let U have every field coefficient equal to 1/2 and D=1024. Then DU=512 in every coordinate. Every fixed-shell challenge difference has even coefficient sum and so do all its signed negacyclic rotations. Hence multiplying U by that difference gives small integers. Two [examples](../../bench/akita-opening-chain/results/weak-division/parity.csv) give peak absolute products 2 and 1. These concern what can be inferred from a short product alone. They produce no complete opening. The existing proofs retain their explicit checks.

See the [audit and reproduction commands](../../bench/akita-opening-chain/research/weak-division/README.md).
