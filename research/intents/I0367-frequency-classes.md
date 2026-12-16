---
id: I0367
from: [I0001, I0167, I0175, I0256, I0266, I0292, I0322, I0350, I0351, I0353, I0354, I0355, I0357, F2285, F2286, F2441, F2463, F2467, O0113, E02674, E02675, E02676, E02677, E02678, E02679, E02680, E02681]
keywords: [grand product, frequency classes, histogram, table permutation, low-bit lookup, multiplicity, repeated roots, Akita]
---

# Can the distribution of multiplicities replace all 32 count planes?

The [layer proof](I0256-binary-trace.md) uses one position per bit of each multiplicity, as in [FlashProve §11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L110-L172). The [profile](../observations/O0113-low-bit-operators.md) suggests looking beyond a narrower fixed radix. [Halo2](https://zcash.github.io/halo2/design/proving-system/lookup.html) uses permuted columns of both the input and lookup table. Here the input can stay in its original order, including a virtual linear expression. Only the dictionary is permuted.

[Celer §§3–4](https://opencryptology.org/2026/1453/text) groups the rows by exponent digit in Pippenger’s algorithm and authenticates a table permutation for each window. The full-count order here corresponds to using one window. The questions for Akita are how to avoid work proportional to a large maximum count, how to verify the occupied classes on tuples and how few short coordinates their physical representation needs.

## One row per key

Take a public dictionary D with M rows and a bag K of N required occurrences. For each distinct multiplicity j, collect the rows of multiplicity j in a bucket Bⱼ. Include all unused rows in B₀. Commit by Akita to a concatenation of the buckets and bind the increasing list of occupied pairs (j,|Bⱼ|) before the product challenges. Within a bucket the order does not matter. The verifier checks nonempty lengths, Σ |Bⱼ|=M and Σ j |Bⱼ|=N as natural numbers. Every factor must be tied to the actual source.

For a bag S let P(S,z)=∏_{x∈S}(z−x). At each of two independent field draws z compute one set of bucket roots Rⱼ=P(Bⱼ,z). Require both

    ∏ⱼ Rⱼ   = P(D,z)
    ∏ⱼ Rⱼ^j = P(K,z).

Exponent zero has value one even on a zero base. No division, public upper bound on a private count, bitness test or deficit digit is used. Both products use the same roots. The first formal equality forces the exact multiset of public rows, the second forces the exact multiplicity-expanded multiset. With unique keys, a row in Bⱼ must therefore occur j times in K. With duplicate dictionary entries only the aggregate at the repeated key is determined. Assign all hits to a single copy and the remaining copies to zero for an honest encoding. No application may rely on distinguishing such copies without a further label.

[The scalar proof](../Akita/FrequencyClasses.lean) gives conditional error at most max(M,N)²/Q² for a field of size Q. If either identity is false, choose one false identity fixed before both draws and use its root bound twice. There is no union over keys or occupied buckets. Even a multiple of the characteristic is a genuine root multiplicity in a formal product. Metadata sizes, mass checks and exponentiation are over integers. Reducing counts modulo the field characteristic would change the claim.

## Why the second histogram may be small

Let r count the different positive multiplicities. Their sum is at least r(r+1)/2 and at most N. At most one zero class is needed. This gives a uniform bound on the number of roots and the public shape. It does not ensure a smaller recipient packet. A naive two-trial transcript needs 32 bytes per occupied class just for the roots on a 16-byte field. Public count lengths leak the distribution of frequencies. A public key histogram would reveal each key as well.

The table has M rows even if every key is hit. Compare against the [padded excess](I0354-anchor-padding.md), [radix product](I0353-radix-product.md) and one untrusted count per key supporting a log derivative. With signed widths of 16 bits, any 17-bit scalar key takes two words before packing. A tuple may require more. The low-bit saving here comes from replacing one position per digit by one short dictionary row and sharing each product across two checks.

Open costs include the public product, packing of uneven buckets, reduction of many roots, authentication of all compressed tuple coordinates, common time and column points, and whether fewer entries actually reduce the padded Akita groups. The work still includes the N occurrence leaves. This is a different transcript from the measured proof. It has no claimed privacy, lattice extraction or Fiat–Shamir result.

See [F2531–F2538](../Akita/FrequencyClasses.lean) and the [axiom inspection](../../bench/akita-opening-chain/results/frequency-classes/axioms.log).
