---
id: I0633
from: [I0001, I0485, I0486, I0618, I0627, I0632, F4100, F4178, F4179, F4202, F4285, E04508, E04509]
keywords: [one-sided comparison, floor quotient, signed query, free residue, vocabulary, low bits, radix, upper bound]
---

# Can one directed comparison absorb both corrections?

In [the absolute-sum proposal](I0632-absolute-query.md) the verifier only needs an upper bound on the score. Split the auxiliary query as C=A−B with nonnegative 16-bit coordinates. Use the exact gain product Y and a positive step s. At a fixed positive integer p write the registered row W=pV+r by floor division. Hence 0≤r<p even at negative entries. For a verified radius ‖W‖≤pR and query error ‖Y−sC‖≤se,

    W·Y ≤ s(p V·C + (p−1) Σ A + peR).

Use the signed word with a sparse high digit. Let T be the last safe raw score. Bind just one public integer L≤floor(T/s) and require

    p z = L − p(eR + V·C) − (p−1) Σ A.

A nonnegative z certifies the true score. Every negative displacement still needs the appropriate exact check. A high positive displacement still needs its index and digit. Retain the exact leaders, input embeddings, strict tie rule and output policy. Even overlapping words suffice. Use the loose coordinate bound on C to recover its small energy and only then recover the distance and the integer identity.

The prover can choose L with residue (p−1) Σ A modulo p by rounding down, then decrease it in steps of p. In the [shifted-ceiling search](I0618-lower-ceiling.md) use a reduced offset f≤floor((T−s(p−1) Σ A)/(ps)). The transmitted value is L=p f+(p−1) Σ A. In particular p=2 retains the old centered absolute-sum displacements exactly with A the positive part. There is no separate scalar for the sum or for the two low bits. The new linear coefficient uses the same sum of row weights that already carries L. At p=1 neither A nor the extra range word is required. Charge the extra word and coefficient for the other choices.

Compare the same step first. Then estimate the smaller one-sided error directly from the gained input and test different p and steps. V is an auxiliary product. Changing p per position can require another matrix read, and the fine exact matrix remains necessary. A mixed estimate is a limit on the possible benefit until the extra work is priced. Inspect all predictions and both score tails, including top twenty and low-confidence rows. No change to the generated sequence is permitted.
