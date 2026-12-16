---
id: I0433
from: [I0001, I0149, I0150, I0218, I0266, I0284, I0327, I0328, I0338, I0398, I0406, I0432, F0687, F0688, F0689, F0690, F0691, F0692, F0694, F2371, F2372, F2373, F2374, F2678, O0072, O0075, O0111, O0154, O0157, E00391, E00392, E00393, E00394, E00395, E00396, E03012, E03013, E03014]
keywords: [sparse attention, rolling cache, sink tokens, Akita, power of two, terminal transpose, GQA, mirror tail, packing]
---

# Can local and full heads share a smaller occurrence tree?

A register-time mask can remove whole score and exponential occurrences. At [acceptable quality](I0432-quality-time.md) this could matter more for proving time than shrinking another short table. [DuoAttention](https://arxiv.org/abs/2410.10819) selects global and streaming heads. [StreamingLLM](https://arxiv.org/abs/2309.17453) motivates the initial keys, and [Mistral](https://arxiv.org/pdf/2310.06825#page=2) uses a rolling cache. The [earlier Qwen3 calibration](../../bench/runs/qwen3-sparse-attention-quality.json) used a different quantizer, window and cost model. Use one public choice of attention domain per head across all prompt lengths, preserving absolute positions for RoPE and the same domain in inference and verification. A shorter context has no approximate cache eviction during proof replay.

## A dyadic row width with an arbitrary window

Number positions from zero. For S initial keys and W>0 recent positions including the current token, let B=S+W be a power of two. Key j is visible in row i exactly when j≤i and either j<S or i<j+W. Give j column

    c(j) = j                         for j<S
    c(j) = S + ((j−S) mod W)         otherwise.

F2948–F2951 show that the first min(i+1,B) columns are occupied exactly once. For c≥S the key in an occupied slot is c + W⌊(i−c)/W⌋. No bitwise wraparound assumption on W is needed. This works with a power-of-two stride even for S=32, W=96. The deployed arithmetic still has to fix a common mask before evaluation and must charge the placement of each physical head.

At a multilinear endpoint let aᵢ and v_c be the row and column factors of a local rectangle. The row sum reads a prefix of v. A transposed direction has weights

    v_{c(j)} Σ_{j≤i<t(j)} aᵢ xᵢ,     t(j) = T for j<S and min(T,j+W) otherwise.

F2952–F2953 give the row and key reductions. Use prefix differences of aᵢ xᵢ per channel for Q·K or per projected row for the value direction. Merge weights of query heads mapping to the same physical head before the [physical terminal](I0338-union-terminal.md). The scalar coefficient for a rectangle also includes its high address bits. These formulas do not apply unchanged to a secret adaptive mask.

## Use the empty corner

For a full head at padded length T use the [mirrored triangle](I0149-causal-reads.md), a T/2 by T rectangle plus T/2 high diagonals. Match the full head to a distinct local one. Put b=B/2. For T/2≤b² place diagonal index r in the partner's local rectangle at

    (⌊r/b⌋, b + r mod b).

The slot lies in rows below b and columns starting at b, strictly beyond the local prefix. F2954–F2956 prove vacancy, recovery and the linear read at the new coefficient. Use the full head's logical row, key, unit and physical group there. Only the occurrence coefficient comes from the partner. For the remaining empty cells use neutral fractions with zero numerator and denominator one. A slot may have no active pair, so its denominator mask must also be evaluated. Do not assign a unit lookup weight to an empty slot.

For T=1024 and B=128 a local rectangle takes 2¹⁷ slots. A full rectangle takes four such units. With 192 full and 256 local heads there are exactly 1024 units or 2²⁷ slots. The 98304 additional diagonal entries all fit inside the local rectangles. Appending those entries to this layout in a single power-of-two domain would require 2²⁸ slots. A separate tail argument or a forest can also avoid crossing that boundary. A dense triangular layout for all 448 heads needs 235110400 live entries and fits 2²⁸ slots. With the mixed mask, the true count is

    192 T(T+1)/2 + 256 (T B − B(B−1)/2) = 132235264.

All [direct gap](I0327-direct-gaps.md) positions, including attaining keys, are present in this count. The [earlier Q10 proof](I0150-shared-attention.md) could replace a missing diagonal with a known winner. Counts do not measure time. The prefix sums, exception list, maximum and mass proofs, fold operations, PCS parameters, work per correct generation and changed quality all matter. For other lengths change the public proof layout as necessary, keeping the model's mask fixed.

See [Lean identities](../Akita/SinkSlots.lean) and [axiom checks](../../bench/akita-opening-chain/results/sink-slots/axioms.log).

The [larger held-out comparison](../../bench/akita-opening-chain/results/quality-confirm/quality.csv) in E03322 shows 605 strict successes on 1063 questions, against 637 under g26 and 653 under the BF16 stream. Even a five-point loss tolerance remains unresolved on the paired screen. Prefer [complete-history strips](../observations/O0168-strip-proof.md) for a quality-preserving proof comparison. Revisit this mask if a different gate, placement or recovery of older keys changes its quality and the same fixed sequences still cost less.
