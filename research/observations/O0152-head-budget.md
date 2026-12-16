---
id: O0152
from: [I0184, I0327, I0392, I0406, I0413, I0418, I0419, I0425, F2874, F2875, F2876, F2877, F2878, F2879, F2880, F2881, F2882, F2883, F2884, F2885, F2886, F2887, F2888, F2889, F2890, F2891, F2892, O0043, O0132, O0143, O0146, O0150, O0151, E02954, E02956, E02957, E02960, E02961, E02963, E02964, E02965, E02967]
keywords: [Qwen3-0.6B, Qwen3.5-9B, Qwen4-35B-A3B, signed range, 16-bit gap, partial rotation, reciprocal gain, attention]
---

# Two future targets admit a direct 16-bit gap certificate under the proposed grid

## Conditional certificates from actual base Q/K gains

Use the [recorded BF16 slices](O0146-qwen-gates.md) and [integer bounds](../intents/I0425-head-budget.md) on every non-recurrent attention layer. Use the 256-wide direct grid, Q10 inputs, effective gains rounded to Q8, Q8 phases of radius at most 257, 64 rotary coordinates, 192 unrotated, common root h=⌊√(16S+4295)⌋ and shifts 8/8. Shaping the divisor is allowed if it only increases it and respects the chosen common row. The bound holds for all integer input vectors under this arithmetic. Check integer roots, overflow and fallback separately in any realization.

| Target and gain choice | Layers | Largest unit-scale gap bound | Largest common γ on the tested grid | Gap bound there |
|---|---:|---:|---:|---:|
| 9B original | 8 | 61897 | 263/256 | 65097 |
| 9B balanced by pair maxima | 8 | 61897 | 263/256 | 65117 |
| 35B original | 10 | 48203 | 300/256 | 65150 |
| 35B balanced by pair maxima | 10 | 43399 | 318/256 | 65480 |

For the original unit-scale rule every coordinate has magnitude at most 194. Thus a direct score gap alphabet is possible before seeing activations. The balanced rule changes actual gain codes and, at other γ, changes the exponential table. These are sufficient bounds. Failure of the comparison at a higher γ does not show overflow is possible. The 35B result concerns the ordinary Q/K scores on selected keys. It excludes pooling, index scoring, selection, other operators, mask verification and proof time. Neither model was run here. No statement about preserving its reasoning follows.

## Different behavior on Qwen3

- Under the same 7/7 shifts used in [O0151](O0151-grid-balance.md), the original Q and K caps 1073 and 8769 fall to 1020 and 1019 after pair balance. Both fit signed 11-bit output. The balanced 6/6 and 5/7 variants fit signed 12-bit output. Nevertheless F2890 shows a b77 gap of 171666 at positions 0 and 1 using a single raw component of magnitude 64, despite no observed overflow in the validation sample.
- Under the Q14 reciprocal, joint 10 fit has maximum K bound 5243017 versus 1154879 before the fit. F2891 gives an actual local code 5069456. Of 1792 frequency-layer blocks only layer 0, frequency 50 fails the sufficient signed 22-bit certificate. Its two nonzero products are 14001 and 180. Exact refactorization of those two products still forces an absolute key gain of at least 4667.
- With the same first zero query component and gain limit 1866, the best tested pair vector (0,36,389,5) at that block gives relative operator error 0.1239282272 and cap 437012. The unbounded fit within signed 16-bit gains has error 0.1239281802 there. Changing a single product by one gives another solution (0,10,1400,18) at 0.1239282359. Combining either small solution with the other fitted blocks restores the signed 22-bit sufficient certificate. This comparison is before activation rounding. Actual inference and any revised packet size have to be tested.

The local examples use inputs permitted by the operator. They need not be reachable from actual text. See [procedure and units](../../bench/akita-opening-chain/research/head-budget/README.md), [hybrid envelopes](../../bench/akita-opening-chain/results/head-budget/hybrid.csv), [direct](../../bench/akita-opening-chain/results/head-budget/direct.csv), [reciprocal](../../bench/akita-opening-chain/results/head-budget/reciprocal.csv), [gap examples](../../bench/akita-opening-chain/results/head-budget/gap-witness.csv), [failed block](../../bench/akita-opening-chain/results/head-budget/fallback.csv) and [repairs](../../bench/akita-opening-chain/results/head-budget/repair.csv).
