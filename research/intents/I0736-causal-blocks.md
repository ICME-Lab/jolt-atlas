---
id: I0736
from: [I0001, I0098, I0181, I0433, I0611, I0638, I0641, I0643, O0387, O0388, E05266]
keywords: [long context, causal attention, projected residues, signed source, sequence length, memory, GKR, token blocks]
---

# Can a long request keep one causal proof with bounded work buffers?

Use the entire finalized sequence, with P prompt tokens and R supplied response tokens, T=P+R−1 executed positions. A long prompt with fixed R gains nothing from counting prompt positions as predictions. Keep all keys of all earlier blocks in every later query. Compare the physical allocation of the existing 1024-slot Q4Head34 and the work to supply its ideal logical requests at 4096, 8192 and above.

## Block plan

Use query and key panels of 1024 positions. Use the [reflected triangle](I0611-row-return.md) and short diagonal only for a diagonal panel. Tiles strictly below the diagonal are full rectangles. Maxima and the two adjacent mass sums are global to the row. A per-panel normalization or independent set of prompts would change the claim. A full row needs just a constant number of counters for any fixed trial shift. Scores for one panel of queries can be kept during the monotone search. After the chosen shift, accumulate AV across the same key panels and add the deficit on just the true diagonal.

Avoid retaining every gap for the request. Reconstruct signed scores from bound rotated Q and K and the row shift. Use one pass for projected counts and a second after the histogram commitment and pole draws. Costs include score regeneration, commitment reads and a plan to discard or replay signed layers. Keeping all linear buffers is also too large at sufficiently long lengths. Keep the token axis explicit in the range, residual and vocabulary work. Separate full-width policies from the fixed-response case.

## Proof interface

Keep the number of sites in any rational slab bounded. Adapt [I0181](I0181-chunked-residues.md) by isolating the 2^17 attention dictionary from the much larger Gate address space. A table per causal tile can hold eight signed limbs per attention address. Gate needs its own partition. Reuse [I0641](I0641-joined-column.md) only after reconciling when the projected coefficients become fixed. The pole comparison, terminal consistency, degree, high challenge coordinates and rejection order require analysis. Charging a separate proof for each tile can make communication quadratic.

Look for common evaluation points that reduce the weighted reads of rectangular QK blocks to shared projections. A triangular array of independent coefficients need not admit a small rank. Determine which coefficient matrices can be fixed or generated after the appropriate claims to make an efficient prefix pass possible. Keep maximum per-chunk error and the additional batching cost separate. Verify the extra integer conditions for counts, trace coordinates, rotary phase registration and the row quantizer.
