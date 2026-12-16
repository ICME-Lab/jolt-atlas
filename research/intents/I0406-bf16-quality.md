---
id: I0406
from: [I0001, I0038, I0053, I0265, I0266, I0392, I0396, I0397, I0399, I0400, I0401, I0402, I0403, I0404, O0132, O0133, E00362, E00381, E00383, E00384, E00398, E00401, E00955, E02810, E02811, E02812, E02813]
keywords: [BF16 reference, integer inference, quantization, proof cost, reasoning, recursive state, model quality, Akita]
---

# Which integer functions preserve useful inference at lower Akita cost?

Start each design from the original model and its specified evaluation policy. A compressed checkpoint is one comparison. Its availability does not certify the accuracy of its arithmetic or require an Akita proof to follow it. The [architecture survey](I0392-qwen-targets.md) identifies operations and the [finite alphabet](I0402-fp8-mask.md) demonstrates a method for bounding a public action. Either may inform a new quantizer.

## Two obligations with different evidence

1. Given the model identifier, input, deterministic integer algorithm, state and any prescribed randomness, the verifier must check the claim exactly. Specify every rounding, tie, saturating condition, exceptional branch, dynamic scale and bound. Bind the conversion from the base checkpoint once in the registration model. A per-request proof with a substituted quantized model would be a different claim.
2. Establish separately how well this algorithm preserves the reference model's behavior. Pin the exact base revision, tokenizer, chat template, prefill and decoding conventions, attention implementation and all precisions, including higher-precision gates, normalizers and recurrent state. Keep stopping, token budgets, sampling and any randomness policy comparable. Existing floating-point implementations can differ. No proof of the integer execution itself settles model quality.

For [Qwen3-0.6B](I0053-weight-digits.md) earlier Q10 and reduced-grid tests remain useful controls. The [global sweep](../../bench/runs/qwen3-global-precision-sweep.json) has similar top-token accuracy for some configurations with different perplexity or answer format. E00383 also found that few clipped activations did not guarantee a good static scaling. A Q10 baseline for the proof is not a substitute for the BF16 reference on the same input.

## What to measure before making a claim

- Use calibration data separate from test prompts. Compare projection residuals on actual inputs, paired next-token loss, reference-to-candidate KL, logit margins and rank changes on fixed prefixes. Inspect high quantiles and failed cases. For MoE include router choices and for sparse attention include block choices. For hybrid models track recurrent errors by head, layer and age. An algebraic upper bound may only be useful for modulus safety.
- Measure free generations as well. Count correct answers over all samples with confidence intervals by problem, stopping failures, repeated spans, lengths, truncation and answer validity. Include long-context retrieval, reasoning, coding and multilingual prompts as relevant to the intended use. Do not silently exclude unfinished samples. A sampling run against the base itself can estimate generation variability. An inconclusive result and a demonstrated small loss are distinct.
- Compare at matched context length, output budget and sampling settings. Show curves at several quality tolerances instead of treating one paper's tolerance as a requirement. State which changes are clearly dominated, which have insufficient evidence and which merit further testing. Use free generations to assess quality. For proving cost fix both complete sequences as in [I0432](I0432-quality-time.md), include every required prediction and count all proof attempts for each matched request. Separate quadratic attention and setup costs.
- Count cost at the actual Akita boundaries. Include full registered images, padded group sizes, signed response range and admission, physical lookups, range remainders, exceptions, model reads, verification and any dynamic scale operations. Distinguish reducing mathematical work from crossing a catalog threshold and from measured proving time.

## Initial directions

Preserve precision in cheap operations and compare several possible fixed grids where changing the grid removes a whole digit, plane or table. A nonuniform distribution can be exploited with a calibrated lattice origin, dyadic scales, bounded digit mass or separately authenticated exceptions. Prefer a representation change preserving the integer output if it gives the same gain. Test an actual arithmetic change against the original model and the best current integer baseline. Derive the arithmetic and its cost before selecting a candidate for a new implementation.

See [the quality evidence](../observations/O0134-bf16-quality.md).

The [independent generation panel](../observations/O0213-quality-confirm.md) favors retaining the full-history common-mass procedure for fixed-response proof work. The contrast between raw and address-eligible results for Group17p10 is large. Treat the [address redesign](../observations/O0210-plateau-repair.md) separately so that a representational constraint does not masquerade as a quality loss.
