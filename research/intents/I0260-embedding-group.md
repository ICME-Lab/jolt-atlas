---
id: I0260
from: [I0001, I0155, I0230, I0234, I0254, I0259, F0435, F0740, F0749, F0751, O0089, O0104, E02117]
keywords: [Maverick, embedding table, untied head, token multiplicity, initial residual, signed limbs, vocabulary padding, Akita]
---

# Can the whole embedding table use the delayed trace catalog?

The [registered model](../observations/O0089-maverick-products.md) excludes the untied embedding. Represent the entire embedding in the same 237-polynomial catalog as the [residual links](I0259-state-link.md). Count this group as another commitment and proof. The statement must fix the intended embedding registration independently of the purported proof. Check the restored integer matrix against its public source digest during registration.

## Packing and projection

The vocabulary has 202,048 rows. Pad to 2¹⁸, including centered low-limb digits for zero values. Use sixteen vocabulary buckets of 2¹⁴ rows, five 1,024-feature pieces and two signed limbs for each entry. That fills 160 polynomials with 24 variables. Set the remaining polynomials to zero. The reader combines the two limb evaluations as low + 32,768 + 65,536 high. A raw pair of zero coefficients represents 32,768.

Bind the input batch, slot order, embedding pin and first trace registration before choosing the channel point f, piece coefficients b and position point t. For recipient s with token IDs Aₛ, compute

    U(v) = Σ_g b_g Σ_i eq(f,i) Emb[v,1024g+i]
    Rₛ(v) = Σ_j eq(t,j) [Aₛ(j) = v].

At the first layer's left boundary require its claimed scalar to equal Σᵥ U(v) Rₛ(v). This is the [token-weight projection](I0155-embedding-link.md). Repeated tokens must accumulate all of their weights. Bind the 24 initial values before the common sumcheck. After eighteen quadratic rounds, each recipient can derive its own Rₛ from its tokens. The other factor is a common linear combination of the 160 physical values at f followed by the first fourteen vocabulary coordinates, using the upper four coordinates to weight the buckets. Open the whole registered group there. Each endpoint check must derive the exact same initial scalar.

## Evaluation

Measure new registration and opening separately. Account for a receiver with a pinned registration and its own token list. Use an independent integer-table digest, all token commitments, mutated IDs including duplicates and a failed statement with substituted registration. Keep the verifier free of the full embedding and other clients' token lists. Cover the first and last active entries, zero padding and negative weights. This does not certify the GGUF transformation in a proof or the missing internal arithmetic.
