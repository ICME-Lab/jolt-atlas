---
id: I0405
from: [I0131, I0132, I0133, I0184, I0204, I0281, I0392, F0543, F0544, F0545, F0546, F1913, F1916, O0059, O0132, E02807, E02808]
keywords: [Qwen Sparse Attention, indexer, representative cover, ReLU, zonotope, top-k, mixed integer certificate]
---

# Which index scores can disappear when only membership matters?

Consider the [Qwen4 indexer](../observations/O0132-qwen-targets.md). For a single unpadded prefix of length n, use complete four-token groups and the unfinished tail outside the 512-group budget. F2718 gives the first possible exclusion at n=2052. Up to 2051, all visible tokens are necessarily selected. A set-only contract can omit the indexer on a completed short request. In a longer request the old pooled keys may still affect later rows. Bind or reconstruct them if the cache matters. The [caller](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1325-L1350) passes both the mask and the indices. Check the selected backend, packing, padding and reduction order before claiming equivalence.

## One-sided certificates

Use integer scores σ(q,k)=Σₕ max(0,⟨qₕ,k⟩). A positive common rescaling preserves their order before rounding. To use an index tie break after rounding, prove the corresponding rounded inequalities. The [reference selection](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1005-L1013) includes a topk path. Its tied choices cannot be assumed to follow a specified stable rule.

With four heads there are 16 subset sums of q. Their largest pairing with k is σ, attained by keeping the heads with nonnegative scores. For each proposed winner, supply just one subset and a lower bound using its dot product. For rejected groups certify upper bounds. In the [earlier set certificate](I0281-top-set.md) substitute these surrogate scores after proving their ranges and directions. F2717 gives distinctness and correct membership under smaller-index-first ties. Any downstream use of scores or order requires more.

## Transfer a whole complement

Borrow the [Q10 representative argument](I0131-head-cover.md). Bind a candidate pool and a disjoint complement covering every visible group. Prove representative cap σ(a,k)≤U and squared norm ‖k‖²≤R on the complement. For each target subset A choose integers p>0, h≥0 and 0≤cᵢ≤h, shared across covered keys. Check

    pT−hU ≥ 0,
    R ‖p Σ_{i∈A} qᵢ − Σᵢ cᵢ aᵢ‖² ≤ (pT−hU)².

F2716 gives σ(q,k)≤T on all covered keys. For T≥0 the empty subset is free. Other subsets may use different mixtures, allowing head splitting and permutations. For example, two target heads both equal to half an even anchor vector can use that single anchor at half or full strength with zero residual. Fixed head matching can give a positive residual. The segment-sum interpretation is related to [TropNNC](https://arxiv.org/html/2409.03945v1). Compare [IndexCache](https://arxiv.org/abs/2603.12201) and [HISA](https://arxiv.org/abs/2603.28458) for sparse indexing strategies. Here no approximation to a chosen set is permitted.

To omit the complement from the range vector entirely, apply the set certificate just on the pool. Require every winner to exceed the complement cap strictly, or prove tie order for any equality. Authenticate the pool, all new groups visible to each target, key norms, representative caps, subset coefficients, sign and non-wrap checks. The keys are request-specific. The 15 nonempty residual tests can use a small Gram matrix of the two sets of head vectors. Price that reduction and the assignment. [O0059](../observations/O0059-compact-cover.md) shows why reducing score count alone is insufficient. No coverage rate is assumed here.

See [F2714–F2718](../Akita/SparseIndex.lean) and [axiom inspection](../../bench/akita-opening-chain/results/sparse-index/axioms.log).
