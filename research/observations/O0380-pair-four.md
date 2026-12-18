---
id: O0380
from: [O0301, O0379, E05220, E05224, E05225]
keywords: [4B, verifier controls, public sampling, two application lanes, last token, CUDA Graphs, H100, phase timing]
---

# Full response and paired application checks

Run 92 used the [same controls](O0379-four-proof.md) on another H100. The [requested schedules](../../bench/akita-opening-chain/results/qwen3-4b/run92/requests.json) include an instrumented single vector, split accumulators with serial openings and a pair of independently domain separated vectors. The first and second schedules and the complete first segment of each pair agreed byte for byte with the history and space packets of run 90. Repeated inputs are compared on device-worker storage before retrieval. Both 1,001-token responses passed independent strict [verification](../../bench/akita-opening-chain/results/qwen3-4b/run92/reader.log) on each lane. The [paired schedule](../../bench/akita-opening-chain/results/qwen3-4b/run92/pair.log) took 2783.56, 2783.95 and 2782.67 ms including the shared forward pass. Count each decision once. Packets were 3,444,665 and 3,442,868 bytes.

The [one-step public tape](../../qwen3-4b-proof/demo/sample.json) was accepted with token 16. Substituting that policy on the long greedy history gave a valid calculation with 916 matches and first difference at position 30, indexing from zero. The 3,631,980-byte packet failed strict checking. The response with only its last token changed also failed, with all first 1,000 correct. Stopping after 11 matches before the stop token failed despite exact agreement at every target. The [reader controls](../../bench/akita-opening-chain/research/qwen3-4b/controls.py) produced 37 expected rejections including changes to each of six authenticated payloads, either paired suffix, tape, limit, registration, framing and public data. This sample tests acceptance behavior and gives no quantitative soundness claim.

## Device breakdown

The [extra event run](../../bench/akita-opening-chain/results/qwen3-4b/run92/detail.log) measured with the original single bins on the 1,001-decision space case, step 1, for 1,607.81 ms in total. Summing disjoint intervals within each of the four phases gives the following ranking. Values include intervening setup kernels and event overhead.

| Phase | Parts | ms |
|---|---|---:|
| Lead | Early commitment | 114.71 |
| Lead | Ordinary and wide histograms | 46.50 |
| Trace | Rotation and state coefficients | 99.08 |
| Range | Descent to quartets | 72.72 |
| Range | Two parent level checks | 69.06 |
| Range | Word curvature and remaining folds | 48.14 |
| Lookup | Rational descents | 155.52 |
| Lookup | Gate and causal histograms | 69.09 |
| Lookup | Final product reduction | 63.29 |
| Lookup | Sites and leaves | 60.83 |

The [serial experiment](../../bench/akita-opening-chain/results/qwen3-4b/run92/serial.log) spent around 420 ms in openings. The parallel paired lanes spent around 284 ms each. Both split implementations reduced Lookup time to around 408 ms. Use an isolated comparison before extrapolating. Loading 8 GiB from the volume and copying it to the device took 8.087 s on the new worker's first run and 1.601–1.955 s subsequently. These setup measurements include host transfers.
