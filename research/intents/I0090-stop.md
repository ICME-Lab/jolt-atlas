---
id: I0090
from: [I0084, I0085, I0086, F0186, F0187, F0190, F0200]
keywords: [EOS, greedy decoding, causal generation, stopping condition]
---

# How can a known sequence certify the response through its first stop?

There are P input IDs and R response IDs. In addition to greedy selection at each position, require the last ID to be an end marker and all preceding response IDs to be different from it. Chat prompts already contain turn endings, so apply this test only to the response. Here EOS is fixed at 151645. Other stop strings, truncation and stochastic sampling are outside scope.

See the [conditions in Lean](../Akita/Stopped.lean). Sequential generation updates one position at a time. Earlier outputs stay fixed and the next output depends only on causal computation, so agreement on the first R outputs holds for arbitrary initialization of the tail. Including the stopping condition also rules out interpreting the sequence as continuing immediately afterward. Proving that execution follows the model’s rules leaves the factual accuracy of its outputs as a separate question.
