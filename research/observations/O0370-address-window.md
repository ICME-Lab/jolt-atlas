---
id: O0370
from: [I0657, I0695, I0697, I0698, I0699, F4936, F4945, F4990, F4994, F4998, F5001, F5010, O0367, O0368, O0369, E04956, E04957, E04958, E04959, E04960, E04961, E04962]
keywords: [common digit functions, mixed radix, compensation window, integer direction, synthetic scales, table columns, digit permutation]
---

# Fixed digit functions across 517 plans

Run `python3 -B analysis/transfer/address_window.py` from the research directory. The [integer script](../analysis/transfer/address_window.py) uses the 512 independent synthetic rows of [O0367](O0367-shift-cell.md) and the five in-band controls of [O0368](O0368-near-ratio.md). Take the first denominator satisfying the strict order 16383 and the nearest numerator. Use the signed offsets of [O0369](O0369-coupled-direction.md) when shortening the original first word.

## Keeping all old bounded words

For fixed e and displacement extrema L,U, intersect [0,K−1] with [⌈(−8192−zₑ−U)/b⌉,⌊(8192−zₑ−L)/b⌋]. Check that each nonempty end can reach the box by adding the absolute binary displacements until it reaches the lower bound. Take the maximum count over e, multiplied by 2^(m−2). The span rule instead uses ⌈(16385+U−L)/b⌉ compensations. These counts concern full blocks of addresses.

| On the 512 synthetic rows | Min | Lower middle | Max | Counts at 13 / 14 / 15 bits |
|---|---:|---:|---:|---:|
| Denominator | 44 | 6226 | 16151 | |
| Residue bits m | 6 | 13 | 14 | |
| First-word size by span | 4192 | 14336 | 28672 | 91 / 244 / 177 |
| First-word size by occupied blocks | 4176 | 12288 | 28672 | 115 / 245 / 152 |

## Price of one partition shared across rows

Allow a first word of n bits, a 16-bit second and a 16-bit virtual low. Test every partition of n, plus the two low singletons of w. Keep its third bit for the terminal stride and the original high code including the two equality flags. The first word returns one fewer function than its number of parts, since its own value determines the last one given the others.

Choose m from max(2,⌈log₂ b⌉) through 14. For each multiset of digit lengths totalling m, use prefix dynamic programming over the choice of the last digit. Adding length j at position i costs (2ʲ−1)|δ(2ⁱ)|. Add |δ(s)| for the terminal stride with the new m. Count the choice if 16385 plus the total span is at most b·2^(n+2−m) and the digit multiset fits the physical partition. All remaining digits supply compensation. Test also 1096 distinct extra public (a,b) controls from the script's `stress` generator near dyadic changes and inverse fractions with denominators 2,3,4,5,7. These are public parameter tests without an assertion of occurrence on model rows.

| Address bits | Smallest common extra u functions on 517 | One partition | With 1096 more controls | One partition |
|---|---:|---|---:|---|
| 46 | None | | None | |
| 47 | 6 | 3,2,2,2,2,2,2 | 8 | 3,2,2,2,2,1,1,1,1 |
| 48 | 3 | 4,4,4,4 | 4 | 4,3,3,3,3 |

At 46 bits the span test fails even with row-specific permutations on 182 of the 517. At 47 bits, keeping significance order and the two singletons first, requiring a shared cut at bit 14 and at each selected m, needed nine extra u functions in both populations. The search tested all 2048 internal cut patterns. These minima apply to the specified partitions, allowed m, representative selection and sufficient span test.

## Decode checks

Decode both the translated binary plan and the six-return common partition for every one of the 529,408 required coordinates. For the latter, choose the least feasible m followed by the least span and then the lexicographically first residue order. Recompute the offsets at radius 8192. Assign unused digits to the compensation with the first available digit least significant. Both readers returned every original pair. The norm and dot matched the public totals. The all-tie row used the lower copy 1024 times. The strict rows used none. The two perturbations used the two copies 509 and 510 times in opposite orders.

For each coordinate take one extra uniform 15+16+16 word from Python Random seed 5010. Both decoders passed their divisibility, raw cap and edge tests for every word. The translated reader also reproduced both linear corrections. For 96,942 translated and 96,547 permuted words with |h|≤8191, direct signed rounding and the source bound held. The two outer values require the true row sums in the sharp-order theorem, so the local probe deliberately excludes them.

These are address and fixed function counts. The tested permutations do not establish a universal coverage result or a cost in commitment operations, authenticated bits or GPU time.
