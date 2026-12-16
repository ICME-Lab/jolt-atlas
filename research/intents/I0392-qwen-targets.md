---
id: I0392
from: [I0001, I0149, I0155, I0170, I0197, I0230, I0242, I0265, I0266, I0270, I0281, I0298, I0302, I0310, I0312, I0380, I0382, I0383, I0389, I0391, F0692, F0946, F1916, F2652, O0072, O0111, O0113, O0131, E02764]
keywords: [Qwen3.5-9B, Qwen4-35B-A3B, Gated DeltaNet, sparse attention, block quantization, mixture of experts, n-gram, gated residual]
---

# Which proof costs depend on the operator and which depend on the model?

Use [the architecture inventory](../observations/O0132-qwen-targets.md) to select theoretical tests. Qwen3-0.6B Q10 remains a small integer control. Maverick has the matched comparison with FlashProve. Qwen3.5-9B and Qwen4-35B-A3B give a dense and a routed use of the same recurrent core. Start with the language decoder on known tokens. Any claim about a visual input, an existing cache or draft generation must also cover the corresponding encoder, state or acceptance policy.

For quantization start with the [base-model quality question](I0406-bf16-quality.md). The examples of FP8 and four-bit arithmetic below illustrate available structures. The proof-oriented integer function remains open.

## First priority across both models

Can the recurrent proof remove the history of key-by-value matrices? A rank-one update, scalar decay per value head and two different linear reads are stronger information than sparsity of one observed activation. Try a transpose of the [Q10 suffix reading](I0149-causal-reads.md) and [independent value and time projections](I0170-reciprocals.md). Count the surviving scalar or vector intermediates and any late full-field commitments. Include zero gates, resets, initial and final states and the exact location of rounding. A head pair sharing a key may have different decay and write gates.

## Projections and quantization

- Qwen3.5 has gate/up shape 24576 × 4096 and down shape 4096 × 12288. The [two-panel reduction](I0380-panel-product.md) applies to dense products. At a feature point split the 12288 features into three 4096-wide pieces before choosing the same Boolean axes. [O0131](../observations/O0131-twisted-prices.md) illustrates the rank cost of an unaligned split. Projection of the tokens alone has no such guarantee.
- For Qwen4 a concatenated expert axis gives potential weight shapes 1024 × 524288 and 2048 × 131072. The first product needs eight distinct gate/up results through the activation. Summing those results before the nonlinearity changes the function. A common input can still support eight addressed outputs. The down map can use an early mixture only where scaling and rounding distribute. Price [the common-point proof](I0310-common-columns.md) against the [short twisted reading](I0391-twist-pairing.md) and charge the reduction that creates the point.
- For an exact affine group wᵢⱼ=sᵢg cᵢⱼ+bᵢg the offset costs one activation sum per group shared by all output rows. Centering a four-bit code c at 8 shifts 8s into the offset. Separate scale application from the short committed integer code. Row-dependent scales change whether a contraction can move across the product. For block floating point, exploit scales shared across rows and input blocks. Dynamic activation scaling must be derived from authenticated activations. A byte of FP8 does not give an eight-bit signed integer bound after lifting exponents and scales. Equality with floating-point kernels is a different claim from an exact integer policy.
- The [rotary transpose](I0242-rotated-read.md) can touch just the rotary coordinates if the arithmetic and determinant assumptions hold. Keep the complementary coordinates and output gate linked. Both untied vocabularies require distinct input and output model reads.

## Questions specific to Qwen4

1. Use [the set certificate](I0281-top-set.md) twice. For routed experts check the selected eight, their actual normalized coefficients and the separately gated shared expert. For sparse attention check the chosen full blocks, then expand their four offsets and append the tail. Set correctness assumes permutation-invariant use. Prove the order if accumulation is order-sensitive.
2. In sparse attention, when every eligible block fits and no other operation reads scores, can the whole indexer disappear? For longer contexts a sum of four rectified scores is a maximum over 16 subset sums in exact arithmetic. Seek aggregate upper bounds for rejected blocks. Charging 512 selected blocks without certifying discarded ones is insufficient.
3. Price the [embedding projection](I0155-embedding-link.md) on the actual distinct n-gram addresses. Bind the registered table, token IDs, segmentation, offsets, hash arithmetic and scale data. Compare direct public gathers with authenticated subsets. A proof opening that scans every entry of this large table defeats sparse access.
4. Each gated residual write has one channel vector and four multipliers. Test the changes across streams as one outer product before any coordinate rounding. The rank-256 bottleneck feeds elementwise gates. It does not make the final input mixer rank one.

Choose the next benchmark only when the surviving obligations and the corresponding integer function are explicit.

## Common FFN reduction

[The routed virtual FFN](I0456-routed-ffn.md) uses the same model point for Gate, Up and transposed Down. The dense case has a single expert. For Qwen4 the 512 hidden entries make it possible to project each genuinely selected expert first. Retain all eight coefficients and the shared branch, with its own precision. The second reduction can still read every registered matrix. Evaluate this cost on actual routes before predicting a saving. [Maverick supports](../observations/O0176-routed-ffn.md) illustrate how the projection cost changes with batch size. They do not predict Qwen4 occupancy.
