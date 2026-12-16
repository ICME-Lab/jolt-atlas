---
id: I0451
from: [I0152, I0154, I0169, I0186, I0201, I0216, I0370, I0371, I0438, I0443, F0718, F0719, F0920, F1140, F1472, F1479, F2552, F2553, F2559, F2560, O0168, O0170, E02694, E03183, E03184, E03185, E03186]
keywords: [Akita, LogUp-GKR, product tree, weighted sumcheck, padded length, constant suffix, equality polynomial, SwiGLU, paired poles]
---

# Can the prover skip padding without changing even one byte of a proof?

[Exact strips](I0438-exact-strips.md) avoid paying for padded slots. Splitting one hidden matrix into several strips could require another terminal contraction for each strip. In the original [FFN comparison](I0443-virtual-swiglu.md) independent readers already spend much of their time on those contractions. Instead change the prover's evaluation of the original dense messages. Keep all padded values, their multiplicities, the old coordinate order and the single endpoint.

## Keep only the changing prefix

Use 64 high blocks per pole. For T live rows and P the padded width, keep k=ceil(T/(P/64)) blocks, including any zero rows of the last kept block. The layouts under test have P at least 256. For all 64 fixed responses, 23168 of 32256 rows remain materialized in the initial evaluation. The active row count is 22956. This count pertains only to the affected levels of the trees. It does not change the actual FFN evaluations, the committed domains or the packet.

For one pole z the fraction of each vacant slot is the pair (0,z). The scalar counterpart for an empty word is z. Each upward merge squares the constant denominator and leaves the numerator zero. For each pole separately the omitted suffix at height h has constant denominator z^(2^h). Every fold across an inner axis preserves the constant. Keep the sibling axis untouched. Expand once the number of elements per original block would be less than four. The entire two-pole layer then has at most 256 original nodes. No fold ever mixes unequal pole constants in compressed form.

## Sumcheck messages

In the projected fraction pair, joining (a,b) with (u,v) gives (av+bu,bv) and projection at ρ gives av+bu+ρbv. On a constant quadruple the curvature vanishes and the selected endpoint is ρz^(2^(h+1)). For scalar products it is z^(2^(h+1)). When both preceding endpoints are already known, only the curvature is required. Otherwise keep the ordinary dense choice of endpoint, including an incoming coordinate of zero. For each omitted block the inner equality weights sum to one, so only the high equality weight times the constant endpoint remains. Preserve the extra pole weight until the shared bottom. The last mixed-pole correction is unchanged.

[F3074–F3080](../Akita/ConstantSuffix.lean) and [axiom checks](../../bench/akita-opening-chain/results/constant-suffix/axioms.log) cover adjacent collapse, interleaved folds, constant fraction messages, the sum over omitted blocks, shared-bottom correction and tile rounding. F3077 specializes the [earlier aligned-run result](I0371-aligned-runs.md). In particular no inverse of an inactive mass is needed. The argument assumes genuine homogeneous padding. It does not permit skipping a low-magnitude hidden activation at a real token.

Test with the original independent verifier on exactly matching source arrays. Compare both complete packets and side files byte for byte. Measure the effect on the author separately from any savings due to changing the inference function.

[O0175](../observations/O0175-constant-suffix.md) preserves the exact original proof bytes on all 128 combinations. Mean warm author time fell by 13.5% virtual and 11.2% activation. Both modes gained most when less than three quarters of the domain were occupied. Keep the compressed author as a strong control. A shorter hidden direction could use a second high coordinate for inactive channel blocks as suggested in E03211.
