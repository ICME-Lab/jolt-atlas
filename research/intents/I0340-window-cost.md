---
id: I0340
from: [I0001, I0144, I0185, I0254, I0264, I0327, I0335, I0336, I0337, I0338, I0339, F2353, F2364, F2368, F2374, F2375, F2380, O0119, O0127, E02540, E02572, E02592]
keywords: [shifted window, public exceptions, fixed width, tail histogram, Q10, clipped attention, projected lookup, Akita]
---

# When does the split threshold survive the cost of exceptions and words?

Use [the exact shifted construction](I0327-direct-gaps.md) and [the ideal price](I0339-band-price.md). The number of affected cells controls the cost of reducing B. Let T₀ be the first zero, L=B−T₀>0 and g a bound on the largest gap actually to be encoded. Use the smallest nonnegative class j giving a shifted key in [0,B), so j=floor(max(0,D−T₀)/L). For each slot disclose a sorted list on the N live positions. No class is needed at an ordinary position.

## Price the additional information

For k exceptions and maximum class J, each position takes ceil(log₂ N) bits and each class j−1 takes ceil(log₂ J) bits. Use zero class bits if J≤1. Charge eight bytes per slot for k and J, round that slot's body up to the next byte, and charge eight bytes once for B. The verifier checks the class caps, shift products, position order, support and nonwrapping bounds before use. The actual maximum is unnecessary in verification. An honest encoder may enlarge the window or the class cap on other inputs. The list, parameters and cross totals can leak information.

Use [the two-column global test](I0338-union-terminal.md) with 2(S+3) field scalars for S slots, including a displacement direction even on an empty list. On a low split with a lanes, add a fully disclosed low histogram of 2ᵃᵇ elements and 2d coefficients, d=a for binary values and 2a otherwise. Keep the entire coefficient array even if an element can be derived from another test. Each field element costs 16 bytes. The low table is fixed before its own poles. Count all live cells in the high test and one low occurrence per packed word, including any padded lanes in that word's alphabet. A prover still needs all data to compute its projected tables, and an independent verifier must check the global terminal. Do not amortize public data over recipients.

## Make the Akita accounts explicit

- Take the complete mirrored triangle at the next power-of-two length per head, with a word boundary between slots. Ignore inactive low lanes in the terminal projection. Include a field reference for each padded row by a signed encoding of an honest maximizing score. Two 16-bit words suffice for 128 products of magnitudes at most 2047. Use four for signed 24-bit inputs. A verifier only needs the affine reconstruction as a field element. The attainment argument binds it to an actual score.
- Screen signed source widths 8 and 16 including the row words at that width. Use exactly one low word per group of a positions with ab≤w, including unused states in the source width. Apply the low membership test to the intended alphabet. A direct gap uses no low word or low table. A separate late high group uses eight signed 16-bit words per field entry. Keep the ceiling endpoint when checking the integer lift.
- Compare aggregate data before and after rounding each group to a multiple of 2²⁰ entries, with both groups tallied separately. This counts produced data, not the simultaneous peak or a transfer to the verifier. Check selected padded shapes with the [signed planner](../../bench/akita-opening-chain/research/packed-trace/README.md). For the recipient add both commitment and estimated opening payload pairs to the disclosed data. The assumed common read of each group must still be justified.

## Available information

Use only the [archived Q10 aggregates](../../bench/akita-opening-chain/results/plateau-plans/summary.csv) at their stated cutoffs, the observed whole-input maximum plus one, and a separate local-bound case. On the clipped records use the [recorded start counts](../../bench/akita-opening-chain/results/causal-maverick/all/h100/) and check the special last bin. For a chosen integer number of ordinary tail bins, the number of exceptions follows exactly. Compare one record at a time, both together, and clearly labelled repetitions of the same data to isolate a change of population. None of the repetitions measures an actual batch.

The main question is the change in preferred representations. Avoid extrapolating runtime or peak memory. In addition to the omitted proof work, the disclosures make this comparison unsuitable for a privacy requirement without changes.
