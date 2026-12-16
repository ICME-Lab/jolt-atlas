---
id: I0396
from: [I0265, I0392, I0393, I0394, O0132, E02767, E02771, E02778]
keywords: [Gated DeltaNet, low-bit update, coordinate rounding, rank obstruction, centered remainder, quantization]
---

# Does the rounding correction inherit the rank of a state update?

An error E in the matrix written by [the exact rule](I0393-delta-adjoint.md) contributes a contraction with the full adjoint vector for each value column. A small number of outer products would make that contraction cheap. Test this assumption at the 128 by 128 size shared by the [two target configurations](../observations/O0132-qwen-targets.md).

For zero-based i,j consider a sum of two nonnegative outer products

    Mᵢⱼ = i · 1 + 1 · (128−j).

Both factors have values at most 128. For nearest integer division by 256, with ties toward positive infinity, the output Lᵢⱼ is exactly [j≤i]. This gives rank 128 over any field. The centered remainder R=M−256L also has rank 128 whenever 256 and 8384 are nonzero in the field.

Indeed subtract the preceding row cyclically. Each difference has entries mᵢ−256[i=j] where m₀=129 and all other mᵢ=1. A vector x in the kernel of R satisfies 256x=m Σⱼxⱼ. Row zero of R dotted with m is −8384, forcing the sum to vanish and then x=0.

The conclusion concerns unrestricted small outer products followed by the specified scalar rounding. It does not assert that this matrix occurs under normalized Qwen keys. It rules out inferring low linear rank from small factors alone. This very triangle is easy to describe, so the example gives no general lower bound on proof bytes. A different rounding rule requires a separate argument.

The [published storage experiment](https://arxiv.org/html/2611.38968v1) gives a separate reason for keeping state precision explicit. For Qwen3.5-9B it reports paired increases in negative log-likelihood of 0.283 for four-bit recurrent state alone, 0.006 for four-bit KV alone and 0.003 for eight-bit recurrent state alone. The comparison uses nearest rounding, a bf16 baseline, groups of 128, three seeds of 20 WikiText-2 windows and 256 prefill plus 256 teacher-forced tokens per window. It simulates store-time quantization. These results neither measure proof cost nor test a new integer policy.

See [F2668–F2672](../Akita/DeltaRounding.lean) and [axiom inspection](../../bench/akita-opening-chain/results/delta-rounding/axioms.log).
