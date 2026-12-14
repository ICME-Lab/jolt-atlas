---
id: I0141
from: [I0001, I0031, I0084, I0089, I0096, I0104, I0111, I0125, I0128, I0129, I0135, I0138, F0186, F0230, F0534]
keywords: [activation retention, Attention recomputation, delayed reduction, signed integer splitting, position challenges]
---

# Reducing precommitment Attention with position challenges selected later

The prover in [I0129](I0129-trace.md) performs causal inference over all layers once, then recomputes the same Attention after fixing inputs and obtaining challenges. For 1,024 positions even the second pass requires 28×16×1,024×1,025×128/2 products for QK alone. A verifier checking from public intermediates alone still needs one pass.

We consulted [activation storage and recomputation](https://arxiv.org/abs/1604.06174), [SplitZip](https://arxiv.org/abs/2605.01708) for separating exceptions and [FLINT’s delayed reduction](https://flintlib.org/doc/algorithms/linear-algebra/dot-products.html). We handle no floating-point exponents here. We exploit the ability to retain integers before challenges are determined and use only linear forms over the field afterward.

## Which integers to store and how to use them

Each value x entering output projection O in that layer is signed 24-bit. Split it using a centered representative as x = l + 2¹⁶h, −32768 ≤ l < 32768. The range of h is −128 through +128. Signed 8 bits would lose the positive endpoint. Store l contiguously in 16 bits and retain positions and values only for elements with nonzero h.

After receiving 1,024 position coefficients b, take the canonical representative b₀+2³²b₁ for each of the 2 extension-field components. Checking the next learned matrix requires only Σ b x per column. Using 4 signed 64-bit accumulators for Σ bᵢ l bounds each partial sum in each component by 2¹⁰·2¹⁵·(2³²−1) in absolute value. Reconstruct in wider integers only at the end and add 2¹⁶h b only for exceptions. There is no need to reduce the set to one summary before receiving challenges.

One comparison retains only Attention outputs. Another also retains both normalization outputs multiplied by weights in each layer in the same way. Keep challenge timing unchanged and preserve the verifier and messages. Many nonzero high components enlarge the table, so account for switching to a fixed-capacity 32-bit array. Release retained values for each layer as soon as their use ends.

## How often are retained values used?

[Lean F0624–F0632](../Akita/Retained.lean) check negative and positive endpoints, separation of positions and corrections, integer partial sum bounds, base-field reduction and storage. See the [comparison log](../../bench/akita-opening-chain/results/qwen3-fold/hold-checks.log). With full retention, we also computed 28 layers × 3 reductions per request from actual challenges and values used by the path without retention and compared results. At 1,024 positions and 1,001 response tokens, 146,812 of 117,440,512 elements required corrections. Actual data took 235,468,272 bytes and allocated array capacity was 235,674,464 bytes. Reuse ends with that request’s proof and never carries into the next request.

See [all 18 runs](../../bench/akita-opening-chain/results/qwen3-fold/retained-both.csv). We used an M3 Pro, 4 workers and the same Q10 Qwen3-0.6B model, checking 1,001 tokens from 24 inputs. All methods shared top values from ordinary generation in I0134, the I0135 probe and both groups in I0137. Each run used a fresh process and included tracing, registration checking, proving and writing. Input generation and third-party verification were excluded. Each method appeared equally often in every execution position. We report medians over 6 runs. In every run all 4 files matched the existing correct proof and passed verification in another process.

|Retained values|Proving s|Trace s|Prover input preparation s|Of which Attention recomputation s|Prover peak B|Independent verification s|
|---|---:|---:|---:|---:|---:|---:|
|None|28.09|5.669|2.671|1.213|3,867,568,480|2.99|
|Attention outputs|26.82|5.726|1.344|0|3,873,671,776|3.00|
|Attention and both normalization outputs|26.49|5.747|1.135|0|3,833,621,184|3.00|

Full retention saved 0.65–1.77 seconds per trial with a median paired difference of 1.495 seconds. Initial tracing remains and storage added a little time. Full retention peaks ranged from 3,780,422,784 to 3,958,352,960 bytes. Extra buffers can be freed before the later peak, but some runs exceeded the peak without retention. Memory savings are not guaranteed. Transmitted information and verifier recomputation remain unchanged.
