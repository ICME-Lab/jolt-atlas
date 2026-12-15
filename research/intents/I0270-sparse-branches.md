---
id: I0270
from: [I0001, I0092, I0168, I0244, I0257, I0258, I0261, I0262, I0263, I0264, I0266, I0268, I0269, O0031, O0033, O0113, F1690, F1692, F1697, F1703, E02200, E02202, E02203, E02204, E02208]
keywords: [sparse exceptions, affine tails, saturation, SiLU, clamp, translated lookup, quantization, Akita, authenticated positions]
---

# When can an exception list replace a dense family of lookup witnesses?

[The measured distribution](../observations/O0113-low-bit-operators.md) has three SiLU exceptions and two clips at more than 27 billion sites. [Q10 channel slots](I0168-channel-slots.md) target another regime where many exceptional values share a channel. Seek a construction whose soundness does not require either distribution. Distinguish few exceptional sites, few exceptional channels and a dense residual.

## A common construction

Let a central table encode a graph on a small alphabet A. For an exception class j specify a permitted alphabet Aⱼ, an input translation Kⱼ and an output translation Yⱼ. Require the prescribed function f to obey

    f(a+Kⱼ) = Fⱼ(a)+Yⱼ   for every a in Aⱼ.

Constrain the two values by a typed lookup of (typeⱼ,a,s−Yⱼ) against the graph of Fⱼ on Aⱼ. The input used by all other equations is a+Kⱼ. Classes with the same residual graph use the same type. An auxiliary product residue modulo m also survives an output translation by a multiple of m. A translation is valid only if it covers an exact interval of the specified integer function. A small empirical maximum never justifies accepting less.

In the cheapest version supply a length and a strictly increasing list of (address,class) records per request and layer. Bind statement, domain, count, ordered records and signed commitments to the layer before all comparison challenges. Require canonical lengths, addresses in range, allowed classes and an unambiguous dense fallback selected at that same time. The verifier computes every shift and output correction itself. The verifier needs no actual exceptional residuals. Disclosure includes locations and possibly exact clipped quotients. A false omission can only yield a member of the central graph. The same model equation must reconstruct each input using these shifts, with the original integer lift. The displacement is zero everywhere outside the list.

For any surviving linear form of weights w, each sparse component contributes just Σⱼ w(addressⱼ) correctionⱼ. Add the value to the target once. This includes the role and row weights of each changed type column, both poles in a product identity, the high model equation and every later application read of the changed output. No extra polynomial commitment is needed for a public list. If a shifted value enters a product, either keep its unshifted actual output as a checked variable or include the cross terms. Do not push multiplication through multilinear extension. The reduction of scoring, selection and weighted sums to direct linear queries is important for the Q/K/V application.

## A saturated gate

Use g=gw+128 with −H≤g<H, H=4194304 and the [pinned SiLU](I0262-clamp-starts.md) on [−I,I), I=16640. Use [−32768,32640) as the scalar alphabet of width U=65408 shared with up. On the positive plateau use

    Lᵣ=min(I+rU,H−U), 0≤r<64
    K=Lᵣ+32768, Y=4095.

On the negative plateau take K=−Lᵣ−32640, Y=0. The translated intervals are [Lᵣ,Lᵣ+U) and [−Lᵣ−U,−Lᵣ). The final start moves back 8448 values. The two endpoints rule out both an uncovered gap and an accepted result beyond the signed bound. The ceiling of (H−I)/U is 64, necessary per side for a union of scalar windows this long wholly inside each plateau. A sign and six bits suffice. The position has 24 bits for 16×1024×1024 gates in one slot and layer.

At every gate use a single tuple (1−e,A,0,s−Y), with e the exception indicator. The only types are 1 for central SiLU and 0 for the scalar alphabet. A type-zero hit forces s=Y. Use g=A+K in the high word. Use s itself in the down operand, so s times up is unchanged. The old B,T disappear. Retain a second type-zero tuple for up. This leaves 32 roles and 98688 real table rows, plus authenticated counts. Range checks on the high and low parts are separate.

## A clipped quotient

Use an exact public exception label q outside [−2047,2047] and inside [−32768,32640). Place the central a in [−2047,2047] under type 45 and only a=0 under type 46. Lookup (45+e,a,0,0). Then y=a+e q, clipped=a+e clip(q), interpreting both sparse additions as zero off the list. Use G=2048y+R with R in [0,2048) for Q and K and G=y for V. The original normalized low test, model bounds, rotary shifts and signed lifting still apply. The 28 planes (seven starts, flags, clips and remainders) become seven a and six R. The role, time and feature address fits in 23 bits. An exact signed quotient adds 16 bits per record. This is disclosure, even when an ordinary residual remains private.

## Where the saved capacity goes

With [the shared row proof](I0268-interval-stride.md), 118954 attention rows include a type of size 2048. Add 4095 central rows and one singleton. Use seven Q/K/V roles and six R roles. The fifth output check displaced from the gate tree can use two of [the three low vacancies](I0258-router-ranges.md) with complementary values o+2047 and 2047−o. Put the first of the [new head reads](I0269-address-banks.md) in the last vacancy. Its complement uses the fourth domain's [0,65536) type on 3·202048+5120=611264 positions. The cap is at most 65535, so testing x in [0,131072) and cap−x in [0,65536) gives exactly 0≤x≤cap in the field after the small-sum lift. The remaining fourth-domain capacity is 720896, after 50 full roles, eight checks per 40×1024 rows and thirteen Q/K/V roles. The two tables need consistent head indices and independent projection coefficients. No position of either lookup may be lost to padding.

This would change the second occurrence tree from 64 to 32 padded roles and remove 47 signed planes per request. Conditional counts before additional padding are 235 starting from 282, 230 including the new slack, 221 with the small head and 231 with broadcast router roles. The catalog and bank assignment must be checked again. The table layout changes the last pair masks, bounds and public tags. A reorganized role with different weights over the same coordinates must preserve the actual linear forms or add a sumcheck. This is a work estimate.

## Undisclosed and dense alternatives

One can place a bounded number of records in a separate Akita group, binding their bits and active flags before any lookup challenge. At a random terminal the sparse terms become an explicit sum over these records of products of address factors and corrections. The verifier would need a reduction of that sum with individually enforced bit, class and address bounds. If e is the sum of enabled hits per site, an overlap has e≥2. The gate tags 1−e and the clip tags 45+e reject it when p exceeds the cap plus 46 and no other types alias. Including the slot count, padding and claim verification is essential. This is a different protocol and supplies no zero-knowledge guarantee. When exceptions cluster by time vector use [the channel construction](../observations/O0033-channel-slots.md) as a comparison. For a dense or unconstrained workload retain the exact original code instead of assuming a fixed number of exceptions.

[The proofs](../Akita/SparseBranches.lean) give coverage, validity, both low lifts, tag uniqueness below the cap, the sparse transpose, the moment equality and conditional capacity counts. The [axiom reports](../../bench/akita-opening-chain/results/sparse-branches/axioms.log) cover those propositions. They assume correct typed membership and authenticated projected queries. A changed application still has to prove both assumptions.
