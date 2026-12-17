---
id: I0624
from: [I0001, I0392, I0406, I0554, I0609, I0612, I0623, O0313, O0318, O0321, O0331, E04458]
keywords: [Qwen3.5-0.8B, Gated DeltaNet, trained projections, fixed point, activation clipping, key direction, exponent window, first decoder layer, gate error]
---

# Which error dominates on trained recurrent projections?

The [synthetic controls](../observations/O0331-key-window.md) distinguish the value of a finer key from the cost of earlier expiration. Test a natural layer boundary before generalizing either effect. The [pinned configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json) starts the text model with a recurrent layer. Use its 16 matching key and value heads of width 128. Reuse the previously checked complete embedding. Read the weights of the first input norm and attention only. Derive the unpadded causal drives from the [sequential reference](https://github.com/huggingface/transformers/blob/6829bfa6a398c5c0cfab26a4f652586c2a2641c2/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L475-L536), including key and query L2 stabilizers, the decay exponential, learned gating and output projection.

## Isolate inference choices

Use float64 operations on the stored weights as an arithmetic reference. Hold the previous layer and projections fixed. Compare the original sequential floating update with rounded drives and then with the [window change](I0623-key-window.md). The raw value code cap of 4096 may clip real activations even at Q10 precision. Measure its effect separately from the key and lifetime. If necessary reduce the value scale by a power of two, adjusting the normalization stabilizer and requiring fresh bounds.

Select the lowest post-gate squared-error lifetime per head on the first input only. Freeze it across the other inputs. Use no outcome-driven choice at proof time. Measure before normalization, after learned scaling and gate, after the output projection and at the residual. Check the same inputs with a different reference summation or implementation. A short context might not expose a long memory. Exact history length, prompt choice, clock rule, rounding and clipping belong with each observation.

This is an internal error comparison on an actual decoder layer. It omits full decoder arithmetic, cache handoff, sampling, model quality and proof speed. A fixed per-head assignment may later require a common visibility plan or additional proof work, particularly in Qwen4 where several value heads can use one key.
