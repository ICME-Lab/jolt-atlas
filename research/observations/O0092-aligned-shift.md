---
id: O0092
from: [I0243, I0244, O0089, O0091, F1611, F1612, F1613, F1614, F1615, E02020, E02023]
keywords: [Maverick, low digit, range lookup, clamped query, shift alignment, trace size, integer lift]
---

# One 17-bit low range covers every shifted projection in the measured policy

[The 408 sites](../../bench/akita-opening-chain/results/virtual-low/sites.csv) use the policy and scale files pinned by the [real worker](O0089-maverick-products.md). The count is 59,265,515,520 positions after combining the two down projections before rounding and excluding the unshifted vocabulary. Here one position means one scalar shift, for 24 requests, all tokens and all layers. This count excludes normalization, attention arithmetic and the router scale shift. The [unadjusted digit inventory](../../bench/akita-opening-chain/results/virtual-low/all.csv) charges 66,513,272,832 high-byte locations for the reference digit forms before matrix padding.

All 52,017,758,208 non-Q/K positions use at most 17 shift bits. All 7,247,757,312 Q/K positions use 21 to 28. Multiply the shifted numerator by 2^(17−k) in the first case and 2^(28−k) in the second. At a 17-bit split, the first class needs no high digit and the second needs eleven bits. The latter can fit one short coefficient. The [formal result](../Akita/VirtualLow.lean) requires a bounded witness and authenticated table membership.

## Lift conditions

Using the [integer bounds](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#9-range-conditions), the [scaled terms](../../bench/akita-opening-chain/results/virtual-low/bounds.csv) satisfy F1613. In particular, a residual difference can cost up to 2⁴⁰, and a combined down projection can have 16,384 terms with factors bounded by 4,095, 32,768 and 4,096. The largest scaled product bound is 1,152,640,029,630,136,320 in layer 45, close to 2⁶⁰. The offset and packed key terms stay below or at 2²⁷ and 2⁵⁸. The [80,512 checks](../../bench/akita-opening-chain/results/virtual-low/align.log) exercise both sides of signed ties and selected extremes. These are analytic caps and synthetic checks. They assume the inputs and the other range constraints are true.

## Lookup inventory

The [comparison](../../bench/akita-opening-chain/results/virtual-low/aligned.csv) charges the low word everywhere and includes the signed clamp on Q/K. It omits the remaining operations. Both choices leave the low word virtual. The Q/K column includes wide values and remaining high bits, before padding and without the clamped outputs.

| Choice | Logical table rows | Occurrences | Packed Q/K bytes | Dense count bytes over 24 slots and 24 blocks |
|---|---:|---:|---:|---:|
| Common 17-bit low, separate 11-bit high and clamp | 198,528 | 73,761,030,144 | 24,461,180,928 | 457,408,512 |
| 17-bit ordinary low, 22-bit Q/K low, combined key and clamp | 8,511,488 | 66,513,272,832 | 19,931,332,608 | 19,610,468,352 |

The joint design minimizes total rows at 22 Q/K low bits among the joint variants tested. The check enumerated all 4,186,112 valid signed keys of its clamp. One fewer lookup per Q/K cell costs a much larger count table if repeated. The last column assumes four bytes per bin and a separate dense table per slot per two-layer block. A streamed table can change peak memory. No measured speed or PCS charge follows from these byte counts. Neither variant provides the lookup proof by itself.
