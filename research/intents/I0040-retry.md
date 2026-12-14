---
id: I0040
from: [I0009, I0031, F0010, F0011]
keywords: [response shortness, retries, information lower bound, witness-dependent rejection, collisions]
---

# How does resampling for response shortness affect the lower bound on information?

A lower bound on success probability over a Cartesian product need not carry over to draws that pass a witness-dependent norm check. Distinguish retries computed solely from fixed information from retries that can regenerate the original table. If only one accepted response needs to be correct, how does the number of candidates relate to storage?

## Results

The [retry count](../Akita/Retry.lean) assumes q choices per coordinate with invertible differences between distinct values. After seeing all k independently drawn candidates, we may select one using only the retained state and the candidates. If the probability of obtaining a correct response exceeds (1 + k/q)/2 for every input, the retained state must allow recovery of the original information. Keeping the index of the chosen trial when counting collisions increases the probability bound by at most a factor of k.

The denominator includes sequences of failed trials. If only a subset of inputs is supported, other memory can be read after the draw, or values can be regenerated from the original input, reflect those restrictions or additional information in the definition of retained state. This does not imply that the expanded table must remain on the GPU as is.
