---
id: I0591
from: [I0485, I0486, I0565, I0566, F3301, F3304, F3504, F3767, O0293, E04194, E04197]
keywords: [vocabulary projection, row quantile, score gap, exact top twenty, rank, displacement, auxiliary scale]
---

# Can a projection scale follow the score distribution while the inference rule stays fixed?

The score table is already available on the GPU when the exact ordered prefix has been selected. The [33-target stop](../observations/O0293-integer-trace.md) suggests selecting the scale of the short auxiliary vector per target. No response, logit, tape entry, rounding convention or model parameter should depend on this choice.

Let S be a raw score, T one integer below the bottom of the last leader's rounding bin, R the registered radius and e a certified Euclidean error in units of the step s. The unsigned word represents the low part of z = floor(T/s) − e R − W·q. Signed high parts cost five bytes each. A negative one on a nonleader incurs a further eight bytes and an exact edge. Can the two tails be bounded using the raw gap T − S? Can the original bound of 1024 on the integer projection norm be retained?

Try a histogram of gaps divided by a radius-dependent width before the second vocabulary product. Check every chosen scale independently at the reader, even when the histogram estimate is inaccurate. A provably safe omitted positive edit, a heuristic prediction of its frequency and the observed count are different statements. Track both tails and rejection when many scores nearly tie. Keep the old fixed-step route readable and test it on the same device.

[The measured scale](../observations/O0294-readout-grid.md) recovered all tested histories with the existing budget and one byte per target. [The interval](../Akita/ReadoutGrid.lean) also limits this method. All rows in or above the last leader's rounding bin still require an exact score, including ties that lose on ID. A distribution-aware selector could trade the five-byte positive edits against near misses. A separate dense tie certificate would be needed for a worst-case guarantee.
