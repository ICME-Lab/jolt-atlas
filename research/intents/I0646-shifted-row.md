---
id: I0646
from: [I0157, I0517, I0577, I0608, I0644, I0645, F4100, F4421, F4424, O0313, O0349, E04624, E04625]
keywords: [Qwen3-4B-Instruct-2507, signed direction, index bit, affine offset, carry removal, Euclidean ball, linear read]
---

# Can one signed direction plane cover every normalized 4B row?

A [Q10 direction](I0608-squared-radius.md) can have two entries outside the signed word. If a new position is needed on every token, disclosing that position can be costly. Consider a fixed family of 13 signed vectors on the channel axis, the constant and the twelve signs selected by single bits of the zero-based index. Use one signed word per vector per row in a committed array. Recover the logical direction by adding this linear combination to the narrow plane.

## Uniform completeness

Put R=32767 and let M be the largest absolute entry. Use t=max(0,M−R). At energy ≤2686977279, the bound at n=2560 and k=1024, at most two entries can exceed R−t when t>0. Otherwise the three would spend at least M²+2(2R−M)²≥8R²/3. Choose the sign vector to agree, up to global sign, on these one or two entries. Subtract t times that vector with the appropriate sign. What does this cost at the energy limit and which smaller families fail? Compare to a single constant offset whenever the width permits it. Replay actual outliers as well as synthetic tight pairs.

## Read the same logical value everywhere

The representation need not be unique. Permit arbitrary signed coefficients. Before using a bound on any decoded coordinate, lift the energy using the loose bound from all 14 words and the independently bounded norm field. Then apply the [local prefix argument](I0644-fine-prefix.md). Use the recovered direction for the cross term, energy, predecessor, residual and every projection. No support test or data-dependent address is necessary. The sign basis is fixed in registration. Its evaluation against a product weight needs only the coordinate differences and ordinary sums. A common coefficient set can be opened with the same time directions. Account for the new narrow reads at the terminal even if most honest coefficients vanish.
