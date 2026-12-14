---
id: I0044
from: [I0014, I0030, I0043, F0007, F0020, F0022]
keywords: [Fold randomness, block pairing, extraction, cancellation, response reuse]
---

# Which block correspondences allow shared Fold randomness with separate responses?

Even if multiple responses use one random value, we may be able to extract the contribution at a given position from the same two branches if only one position changes within each response. Reusing that random value at two positions within one response allows cancellation. Can we express this boundary as a condition on the block layout for each random draw index?

For reused qa or xbO, several checks may need one response. Compare the additional storage required to wait for ZZ from different segments with the number of responses required to process them separately. Group blocks into a single response only if a common map applies to all of them.
