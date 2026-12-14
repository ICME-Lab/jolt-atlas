---
id: I0085
from: [I0009, I0020, I0028, I0038, I0079, I0084, F0165, F0168]
keywords: [greedy decoding, vocabulary projection, argmax, tie-breaking, integer gaps]
---

# Can a single integer gap handle rounding and maximum comparison across the vocabulary?

Round integer vocabulary dot products Aᵢ to floor((Aᵢ+512)/1024) and return the smallest ID attaining the maximum. Send only the chosen ID w and its single unrounded value. With Y the rounded value the verifier computes from it, use

```
gᵢ = 1024Y + 511 − 1024·[i<w] − Aᵢ
```

If all g are nonnegative and g_w matches the gap in 0..1,023 obtained from the transmitted value, the winner is determined. There is no need to round every Aᵢ. See [Causal](../Akita/Causal.lean) for the exact equivalence and a counterexample omitting the winner check. Unique recovery of integer gaps in the verification field is a separate condition.

Assuming an upper bound below 2²⁷ for gᵢ, represent each gap by nine signed 3-bit digits. Add 4 to each digit and read in radix 8. Read the winner’s digits as another linear form on the same table. Valid inputs outside the representation fail this experiment. Saturation is impermissible.
