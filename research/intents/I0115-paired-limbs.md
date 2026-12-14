---
id: I0115
from: [I0001, I0073, I0092, I0094, I0098, I0103, I0104, I0111, I0113, I0114, F0226, F0228, F0231, F0388, F0392]
keywords: [SwiGLU, paired top digits, signed remainders, cubic interpolation, sumcheck, witness packing]
---

# Can moving top rounding digits into unused SwiGLU space eliminate one witness table?

We exploit repetition of the same operations across 28 layers and the fact that only the top digit of a quantization remainder is binary. Each position, layer and column has 12 roundings. With 9 Q10 and 3 Q16 roundings, there are 9×3+3×5=42 ordinary octal digits and 12 signed top digits. The signed values are −1 and 0. We do not assume that products or activations themselves take only these two values.

[Plonky2’s BaseSumGate](https://github.com/0xPolygonZero/plonky2/blob/main/plonky2/src/gates/base_sum.rs#L60-L74) checks digits with a product having as many roots as the radix. [Jolt’s table decomposition](https://eprint.iacr.org/2023/1217) uses small tables and low-degree composition. This experiment can reuse the range expression for four-valued digits in the [SwiGLU check](I0094-mlp.md) and the same histograms for the first 2 rounds. The new question is whether the digits fit in scattered gaps across 3 tables while retaining coefficients for separate rounding equations.

## Positions and degrees

Each table has 16,384 rows of 1,024 elements. Let T be prompt plus response length minus 1 and R the number generated through the first EOS. Low digits and differences for all candidates need 1,176 T + 1,341 R rows. They fit in 3 tables under the existing T ≤ 27 and R ≤ 12 limits. Each of the other 3 tables uses units of 256 rows and previously used 3×19=57 units. Assigning 4 operations per unit and pairing adjacent top digits gives 3×21=63 units. The last unit remains zero.

From x,y ∈ {−1,0} form u=x+2y+3 and pass u−4 to Akita. Check u(u−1)(u−2)(u−3)=0 and set Y=u(u−1)(7−2u)/6. Since y=Y−1 and x=u−1−2Y, rewrite the original linear term A x + B y as A(u−1) + (B−2A)Y − B. A,B incorporate each operation’s challenge, position, column and original digit place. Outside the relevant rows set both coefficients to zero and continue the four-value range check.

Include reconstruction inside the summand of the 18-axis sumcheck. Applying the reconstruction formula afterward to one opened multilinear evaluation generally differs from evaluating the linear combination after reconstruction at each coordinate. Check the degree, when all evaluations become binding, the layout for two requests and additional communication and runtime separately.

## Conditions and counterexamples

[Lean checks F0394–F0405](../Akita/PairedLimbs.lean) prove a bijection between four values and digit pairs over a field where 6 is invertible. This covers both recovery of correctly encoded inputs and correspondence of every in-range value to a legal pair. Over a field of odd characteristic, a quadratic cannot produce the upper digit sequence −1,−1,0,0 for this encoding. The midpoint of 0 and 2 illustrates why reconstruction after interpolation fails. At midpoint 1 the upper digit is −1, while the mean of the reconstructed endpoints is −1/2.

The numerical term has degree at most 4 and the four-value expression times the equality polynomial has degree at most 5, both within the existing bound of 9. Fix 18 top-digit values together with the other 171 gate values before sampling the last 6 axes. [F0231](../Akita/GateFold.lean) assumes at least one of 64 errors is nonzero. The same assumption works with one empty slot. These guarantees concern local equations. System-wide security, including noninteractive conversion via a public hash and Akita extraction, remains a separate issue.

## Comparison on identical inference

Using the original Q10 weights, we compared sequential generation against batched computation with a causal mask. Japanese had 26 rows and 11 predictions with 8,945,664 matrix products, 745,472 intermediate states and 1,671,296 classification products. English had 27 rows and 9 predictions with 9,289,728, 774,144 and 1,367,424 respectively. All matched. We wrote prover inputs directly into 6 tables. Independent decoding by quotient and remainder matched all original active digits, 19 gate values, differences for every candidate and auxiliary values. Both examples use all 4 symbols.

|Quantity|7 tables|6 tables|
|---|---:|---:|
|3-bit array per request|42 MiB|36 MiB|
|Expanded array at depth 7|13.34375 MiB equivalent|11.90625 MiB equivalent|
|Root output coefficients for 1 request|39,673,856|39,268,352|
|Root output coefficients for 2 requests|45,721,600|45,457,408|
|Partial evaluations for 1 request|44,032|43,008|
|Partial evaluations for 2 requests|65,536|61,440|
|Reduction for 1 request|8,496 B|8,768 B|
|Japanese proof body|83,679 B|83,970 B|
|English proof body|83,955 B|83,960 B|
|Body stored jointly for 2 requests|94,683 B|95,141 B|
|Total bodies delivered for 2 requests|170,230 B|170,634 B|

We distinguished [schedules](../../bench/akita-opening-chain/results/qwen3-fold/six-schedules.csv) from [actual byte counts](../../bench/akita-opening-chain/results/qwen3-fold/six.csv). Weights, model constants, requests and auxiliary values are common. We fix 18 more values before opening and open 1 fewer value at the end. The difference is 17×16=272 B. Each additional path shrinks from 1,072 B to 1,056 B. Auxiliary values of 9,059,096 B and 9,411,176 B still dominate transmission.

In [GPU measurements of root digits](../../bench/akita-opening-chain/results/qwen3-fold/six-fold.csv), [pairwise addition](I0114-packed-response.md) took median times of 6.516 ms and 6.513 ms standalone and 5.307 ms and 5.313 ms jointly. Only the right side changes subring embedding stride from 2 to 4. Bounds for all coefficients are 19,584 standalone and 11,904 jointly. We checked outputs of all 3 methods and every reused partial evaluation against the standard implementation. A different term dominates the [whole process](I0116-profile.md).

Using the [verification data](../../bench/akita-opening-chain/results/qwen3-fold/six.tar.xz), a verifier without digits checked standalone requests and both sides of the joint opening. It rejected 148 and 147 mutations standalone and 196 and 195 jointly. We also mutated each of the 18 new values individually.

Separately we generated proofs from scratch with incorrect witnesses. The terminal equality failed for 3 input cases, 4 changes to only one component of an encoding, the first vocabulary digit, the end of the low digits, gate distance and carry. Prover input checks stopped an out-of-range symbol and a modification to the unused final unit. These 2 cases do not count as rejection of invalid proofs. An alternative legal encoding of the same zero was accepted.
