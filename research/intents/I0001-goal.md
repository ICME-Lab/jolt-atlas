---
id: I0001
from: []
keywords: [Akita, LLM inference, polynomial commitment schemes, FlashProve, integer inference]
---

# What would it take to prove LLM inference efficiently with Akita?

Fix the model and input. Seek a construction that lets a third party verify, for each request, that the output matches the specified integer inference procedure. Use Akita for every PCS, including those for the model and intermediate tables. Aim to match FlashProve's proving speed and peak memory use under the same conditions.

Use the [results of replacing only Ω](../../bench/akita-opening-chain/omega/README.md) for comparison. Leave the prime field, extension degree, witness selection, order of random draws, and division of precomputation open. Candidate numbers record the history of the discussion. They determine neither which method to adopt nor the order of research.

For the public intermediate values, start from [the FlashProve and Q10 cross-check](I0148-existing-qa.md) and the [earlier decision log](../../decision-log/LOG.md#L98-L112). The archived Qwen layer and the current full-request verifier answer different parts of the question.
