---
id: I0138
from: [I0001, I0031, I0086, I0089, I0111, I0113, I0124, I0127, I0129, I0135, I0136, I0137, F0499, F0500, F0502]
keywords: [independent proofs, next-token prediction, resident registration, WikiText-2, Qwen3-0.6B, steady-state throughput]
---

# Cost of proving successive requests unknown in advance with one model

[FlashProve measurements](https://github.com/anthropics/FlashProve/blob/main/guide/performance.md) primarily predict one next token from 1,024 inputs and separate initialization and registration from steady-state operation. [Sable](https://arxiv.org/pdf/2611.14083#page=27) also registers fixed tables and opens them each time. [zk-Sable](https://arxiv.org/abs/2612.01392) uses recursion to present individual clients with results from a joint proof. Here proofs are separate from the outset and require no contents of other requests. We impose no hiding requirement for weights or the client’s own trace.

## Claim for a single prediction

Reinterpreting the same sequence of 1,025 tokens from P=24, R=1,001 to P=1,024, R=1 leaves 1,024 positions requiring causal computation in both cases. The former implies the latter. The converse fails because a sequence that cannot be generated from the first 24 tokens can still have a correct final prediction. For a single final prediction we therefore use a dedicated domain, plan and fingerprint allowing a non-EOS output. Use the same winner value, vocabulary and tie rule as when proving outputs at all positions and keep this separate from existing response termination conditions.

Rounding remainders and differences from winners occupy 28×42×1,024+149×9×R rows of 1,024 elements each. At R=1, D has 74 tables and H has 114. The original long response has 156 D tables. The difference affects commitment and reduction for 82 tables, part of the opening and 1,000 final projections and difference computations. Computation across 28 layers, Attention using intermediates at all positions and its verification are identical in this experiment. Savings from weakening the claim do not count as speeding up the original response.

## Fixed and per-request state

Model constants, Akita setup and registration, weight storage and commitment checking, and compiled GPU operations are independent of requests. Continue using weight handles fixed before reading the next request. Rebuild request-derived digits, partial evaluations, challenge history and openings each time. Measure each request from start through completion of its proof files and separately measure the entire run including initial preparation and shutdown.

For the same set of at least 3 requests across runs, compare all public files from fresh launches with those from continuous processing in varied order. Verify in an independent directory containing neither the model itself nor other requests. Also test mismatched combinations of requests and openings or other data and altered interpretations of response length. Distinguish sequential proving in one process from the speed of reducing weights across requests in one batch.

## Independence and measurements

[Lean F0598–F0603](../Akita/Independent.lean) examine order effects when discarding request state at the start of each request and the distinction between a final-token claim and a full response. See [input comparison results](../../bench/akita-opening-chain/results/qwen3-fold/next-input.csv). Use the fixed integer Qwen3-0.6B model and [WikiText-2 validation data](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). Join documents with two newlines before tokenization and take the first 24 nonoverlapping segments of 1,024 tokens. The correct prediction need not match the source continuation. We compared all 151,936 scores between KV processing in groups of 128 positions and batched computation over 1,024 positions. The prover also checked the score sequence hash. Two additional requests used the last positions of responses of 8 and 1,001 tokens.

Elapsed times use Metal and 4 CPU workers on an M3 Pro. These are reference values on a machine in use. Read pregenerated request files, construct integer traces, generate proofs and save them. Ordinary generation time and third-party verification are separate. Transfer time is excluded. Each request was verified in its own process using 8 public files. No running batch mixed requests.

|Measurement|Requests|Entire process s|Median request interval s|Median separate-process verification s|Proving process peak B|
|---|---:|---:|---:|---:|---:|
|[Limit 54, fresh launch each time](../../bench/akita-opening-chain/results/qwen3-fold/session-54.csv)|3|4.82–5.01|2.577|0.15|1,707,349,504 or less|
|Same 3 requests forward and reversed, 3 passes each|9 + 9|25.66 and 24.63|2.491|0.15|1,725,241,536 or less|
|[One next token, fresh launch each time](../../bench/akita-opening-chain/results/qwen3-fold/session-next.csv)|4|23.96–24.61|21.862|2.905|3,319,457,408 or less|
|One next token, 26 requests and 4 repeats|30|697.35|23.301|2.935|3,310,184,704|

Initialization, weight loading and registration checking totaled 2.335 seconds for 30 requests. Overall time averaged 23.245 seconds per request. The difference from the median of 4 fresh launches cannot establish a speedup on identical inputs. Order also affects timing. The 24 first-seen segments alone totaled 563.415 seconds. Median intervals were 5.201 seconds for tracing, 15.830 seconds for application reduction, 1.151 seconds for Akita opening and 23.710 seconds total. Across summed intervals throughput was 43.62 input positions per second. This differs from generated token throughput.

Verification across 24 segments took 2.89–3.03 seconds with peaks of 660,605,632–671,845,632 bytes. Online Akita commitment, reduction and opening totaled 197,163–197,447 bytes. Disclosed auxiliary values took 356,878,532–357,125,352 bytes. We next examine [public values](I0143-traffic.md). The model and registration need not be sent every time.

All 4 files were identical for repeated requests. The [11 rejections](../../bench/akita-opening-chain/results/qwen3-fold/next-negative.log) covered 2 cases using acceptance rules for another length, 2 boundary replacements, 2 winner changes and 5 individual public file substitutions. See [standalone verification reproduction](../../bench/akita-opening-chain/research/qwen-fold/README.md#1024個の入力から次の1個を証明する).
