---
id: I0230
from: [I0001, I0225, I0226, I0227, I0229, I0103, I0111, I0112, I0114, F0381, F0434, F1551, F1552, F1553, F1554, F1559, E01932]
keywords: [Maverick, common opening point, routed experts, signed weight, subring packing, matrix tiling, independent verification, Akita]
---

# Can the entire non-embedding model use one Akita root and one GGUF column order?

Assign every weight polynomial 1,024 rows and 2²⁰ columns. Across the 24 expert layers, a routed gate or up piece has 24 × 128 × 5120 columns, exactly 15 polynomials. A routed down piece has 24 × 128 × 8192, exactly 24 polynomials. Repeat the same column order across the 16 gate and up pieces and separately across the five down pieces. Inside each group combine row projections using common tags for each output piece. The local input includes the expert mask and layer weight. All clients use the same row point and column challenges.

For the remaining matrices, concatenate the columns of 1,024-row pieces. Complete the final row pieces of the router and vocabulary with zeros. Carry destination tags in the local vectors here. This permits different input maps even inside one polynomial. Use identical destination tags for the shared and selected down contributions. Check their projected sum before the single common shift and rounding. Pad unused columns only at the end.

This would have 240 + 120 + 13 = 373 individual model evaluations at one point. Only 15 + 24 + 13 = 52 local inputs and mixed weight vectors of length 2²⁰ enter the shared quadratic reduction. Keep all 373 unmixed weight projections through the Akita partial cut. One false slot must still be detected in a joint execution. Verify the public commitment, all terminal values and the slot's own equations independently of the other recipients' private data. This is one model root. A separate embedding and the inference trace have their own obligations.

## Alignment hypothesis

Write each column as 1024(32b + v) + 8j + u. Fold u, then v, then j, then b, with 3, 5, 7 and 5 bits respectively. If the catalog chooses D=1024, S=128, P=32768 and B=32, use position 1024v+i for row i. The physical ring is the contiguous sequence 8j+u already present in the source. The weight projection fixes i. After eight quadratic rounds, u and v are fixed. The remaining entries indexed by b and j would be exactly the method's extension partials. The fresh Fold response still needs the source after a later challenge. Bound every shift accumulation for a single 13-bit signed digit across all 373 × 32 blocks before assuming signed 32-bit additions.

Compare the concrete layout to an explicit sample of [Akita's packing map](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/field-ring-reduction.md#subring-coefficient-packing-shorter-partials). Separate costs fixed by the dimensions from measured computation and from proof obligations that are still open.
