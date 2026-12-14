---
id: I0142
from: [I0001, I0009, I0031, I0081, I0084, I0085, I0086, I0099, I0104, I0111, I0113, I0127, I0138, I0139, I0140, F0175, F0502, F0622]
keywords: [FlashProve, integer MoE, Akita PCS, routed matrix products, greedy decoding, H100]
---

# Checking the same integer MoE responses as FlashProve using Akita for every PCS

In [FlashProve’s official PyTorch inference engine](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/vllm/integer_model/integer_model/model.py), operations using learned matrices converge at `_product`. We use that boundary. This preserves the order of positional rotation and rounding, normalization, clipping, router, integer exponential table, activation function, residuals and first position covered by the proof. The [official small configuration](https://github.com/anthropics/FlashProve/tree/main/prover/examples/target_small_f2_roomy) and [published proof](https://github.com/anthropics/FlashProve/tree/main/examples/accepted-proof) have identical policy.txt and KL.bin. These two cases use P=16, R=49 and P=61, R=4 for 64 positions. The first case in the [earlier GPU control](../../bench/akita-opening-chain/results/omega/small/metrics.json) matches the former. This cannot substitute for comparison on trained Qwen3.

We draw on [Thaler’s matrix product sumcheck](https://arxiv.org/abs/1304.3812), [FlashProve’s integer model](https://github.com/anthropics/FlashProve/blob/main/docs/model.md), [Sable](https://arxiv.org/abs/2611.14083) and [Akita openings at the same point](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/opening-points-layout.md).

## Keeping down projections together

Split outputs into groups of 512 and collect products added at the same position t and output j. Let f(m) denote the destination sum of matrix fragment m. Xₘ is the input indexed by component k, set to zero at t where that expert was not selected.

    Yₒ(t,j) = Σ_{m:f(m)=o} Σ_k Wₘ(j,k) Xₘ(t,k)

A dense layer of width 1,024 splits into 2 by the high bit of k. An MoE layer adds 1 shared and 1 selected expert. The original integer model rounds once after finishing addition, so individual values need not be sent. The verifier selects X using its own router result and places it back at the same t. Check the router output itself too. An incorrect router requires examining the residual of its product as well. We would prefer to avoid rereading weights absent from a request, but prioritize the overall comparison here.

Fix all public information and the request commitment before sampling challenges. Choose per-output tags λₒ, row equality weights a and position equality weights b and reduce every W to a sum over the same 9 coordinates of k.

    Σₒ λₒ Σ_{t,j} bₜ aⱼ Yₒ(t,j)
      = Σ_k Σₘ (Σ_j aⱼ Wₘ(j,k)) (λ_{f(m)} Σ_t bₜ Xₘ(t,k))

After sampling k, every W has the same point. Alongside weight products this requires every published component to equal the original integer product. Check integer ranges separately to prevent distinct original products and claimed values from sharing a base-field residue. For embeddings the verifier computes only necessary rows from the official public seed.

## Predictions and the second opening group

For the final product over 512 candidates, disclose only integer value v for claimed winner w. Express each other candidate i as v−[i<w]−Gᵢ, representing G with 11 octal digits. For i=w zero the coefficient and always use v directly. This removes the freedom to overstate the maximum. If |logit| ≤ 512·2047·4095, every correct difference is below 2³³.

Akita’s second group contains 2 tables addressed by 6 position bits, 9 candidate bits and the low 3 digit bits. Declaring the input range alone provides no range check. Combine the same signed 3-bit range check and value read as in [I0068](I0068-digit-tree.md) with the weight sum. Keep points chosen after auxiliary disclosure separate and finish weights in 9 rounds and digits in 18 rounds. Third-party verification never receives all weights or other requests.

Publishing intermediate products provides no hiding and may increase communication. Measure separately from the original proof’s hiding, soundness after noninteractive conversion and costs of resident registration and startup.

## Mathematical conditions and formal verification

[Lean F0633–F0644](../Akita/Routed.lean) prove the sum of matrix products with common tags per destination, an example where the order of rounding partial sums changes the result and equivalence of winner selection and the digit conditions. The 28,581,888 actual coefficients fit in 121 tables with 31,719,424 elements. Each digit uses signed representation from −4 through 3 and adds 4 on readout. We also verified that multiplying 13-bit weights by each 32-bit part of quadratic extension field challenges gives an absolute sum below 2⁵³ over 512 terms.

If at least one initial table is wrong and each table is fixed before its designated draws, the initial loss is 19/q with 123 independent tags and 9 row, 6 time and 18 digit coordinates. The next 18 sumcheck rounds of degree at most 9 allow adaptively chosen messages and add 162/q. This assumes that weight evaluations subtracted at round 9 and final digit values match actual openings. The interactive arithmetic bound is 181/q. This figure gives no guarantee of security after noninteractive conversion, PCS extraction or implementation fidelity.

## Proving from identical integer computation

See [execution instructions and standalone verification data](../../bench/akita-opening-chain/research/roomy/README.md). We used the 2 official inputs and 3 new ones. The original implementation uses block-structured synthetic weights. Ordinary SyntheticWeights gives different matrices even when embeddings agree and selected different IDs in all 53 official predictions. Using the [reference engine](../../bench/akita-opening-chain/results/roomy/reference.json), we compared sequential inference starting from the two public prompts with batched inference. The prover also compared hashes of integer sequences for all 512 response candidates.

|Input|P|R|Final ID|Core B|Public values B|
|---|---:|---:|---:|---:|---:|
|roomy|16|49|284|79,064|8,393,188|
|example|61|4|199|79,146|8,392,828|
|constant|64|1|418|79,062|8,392,780|
|new|16|49|210|79,142|8,393,188|
|full|1|64|87|79,047|8,393,308|

See [verification results](../../bench/akita-opening-chain/results/roomy/verify.log). We independently checked all 167 predictions across 5 cases without giving weight matrices to the verifier. Some experts went unselected in constant. The verifier constructs inputs to the inference engine’s matrix products itself. The [25 mutations](../../bench/akita-opening-chain/results/roomy/negative.log) included changes to an intermediate response ID, winner, configuration, public values and opening, plus an inner product check regenerated from inconsistent values from the outset.

Unlike the earlier Ω version, this version makes no calls to the original PCS. Include the large public data volume and verifier recomputation of Attention and nonlinear operations in costs compared at the same input scale.

## H100 comparison with the official version

See the [execution environment](../../bench/akita-opening-chain/results/roomy/h100/machine.json). Both versions generated 8 pairs of the same two responses with 49 predictions per request using public inputs and synthetic weights. The original batched the 2 requests together. The Akita version generated them individually in a resident process. CUDA handled inference and weight projection, while the host handled sumcheck and Akita. The table derives sustained throughput from the time between completion of the first and last pairs. Separate standalone verification times are excluded.

|Metric|Official version|Akita version|
|---|---:|---:|
|Generation process elapsed seconds including startup|12.330|43.111|
|Sustained input positions per second|97.94|26.79|
|Sustained predictions per second|74.98|20.51|
|Average bytes transmitted per request|4,155,605.5|8,472,291|
|Peak GPU bytes during generation|6,051,135,488|1,657,602,048|
|Peak host RSS bytes during generation|1,039,564,800|1,392,734,208|

See [generation and breakdown](../../bench/akita-opening-chain/results/roomy/h100/cuda.log). On the same machine with the small model we fell short on speed and communication volume. Keep these peaks distinct from those including registration. The original [registration](../../bench/akita-opening-chain/results/roomy/h100/commit.json) peaked at 78,224,621,568 GPU bytes. Akita [recommitted](../../bench/akita-opening-chain/results/roomy/h100/register.json) using prepared matrix files and a catalog. During generation the original reads registered keys while Akita recomputes and checks registration.

Median [official verification](../../bench/akita-opening-chain/results/roomy/h100/native-checked.json) took 1.414 seconds. [Akita](../../bench/akita-opening-chain/results/roomy/h100/cuda-checked.json) took 0.775 seconds with Python kept running and Rust launched each time, and 2.383 seconds in one case [launching both](../../bench/akita-opening-chain/results/roomy/h100/client-cold.json). We independently verified 16 cases each and matched final IDs and verification spans. Differences in startup and processing scope prevent ranking the verifiers alone from these timings.

Separately, [checks on 5 cases](../../bench/akita-opening-chain/results/roomy/h100/audit.log) confirmed all 512 candidates for each of 167 predictions and the weight projections. Generated public intermediates and proof bodies also had the same hashes as on Mac. In [independent verification of one returned case](../../bench/akita-opening-chain/results/roomy/h100/returned.log), 4 files matched the previously distributed roomy.tar.xz.
