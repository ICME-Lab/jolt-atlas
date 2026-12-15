---
id: I0229
from: [I0001, I0225, I0226, I0227, I0103, I0105, I0111, F0288, F0434, F1556, F1559, E01928]
keywords: [Maverick, multivariate sumcheck, dyadic partition, column grouping, row projection, partial evaluation, Akita, subring packing]
---

# Which parts of the registered model can share an opening point without padding?

Use the [nine input banks](I0227-model-inputs.md). Cut the column count of each bank into its distinct powers of two. Every member of the bank uses identical cuts. Within a cut of size 2^q use q common quadratic challenges r. All active cuts and banks use the same prefix. Give each row piece of height 2^h a prefix a of the common row point. Choose p ≤ q and commit to 2^(q−p) polynomials in h+p variables. At the terminal read for destination m use

    Σᵢ eq(r[p:q], i) Wₘᵢ(a[:h], r[:p]).

The row and low column point depends only on (h,p) after a fixed permutation. Group the polynomials of the same shape even across different banks. Weighting the reads by the high coordinates happens after opening individual values. A recipient authenticates those reads and reconstructs its own local terminal inputs. It need not know another request's expert choices. Keep the same split and tags for shared and selected down coordinates. A layer label folded into an input is evaluated inside the corresponding sum.

For Akita subring packing with ring dimension D, challenge dimension S and P positions, a partial consumes k = log₂(PD/S) variables. If h ≤ k, save each member's row projection, fold the first k−h column coordinates and retain this vector for its PCS. This costs one set of projections across clients. Preserve the remaining q−p high coordinates until the terminal read. When k < h the intermediate must be extracted earlier. The [partial identity](../Akita/Aligned.lean) does not recover a member once the tag combination has lost it.

Compare the actual catalog sizes of the full non-embedding model at different caps on h+p and commitment width. Splitting all down outputs into five equal pieces creates more uncombined projections than splitting them as 4096+1024. It can pool more polynomials at the same point. Report the true sizes at the first response, the stored inner image, the public terminal values and the recursive witness. Distinguish the sum across roots from the largest live root. These counts leave registration, scalar arithmetic, setup, transfer, intermediate commitments, embedding and rejection work to measure.
