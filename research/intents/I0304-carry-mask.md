---
id: I0304
from: [I0001, I0021, I0103, I0112, I0119, I0135, I0171, I0243, I0296, I0298, I0300, I0302, I0303, F0370, F0374, F2105, F2118, F2131, E02437, E02444]
keywords: [negacyclic convolution, multilinear extension, binary carry, power projection, adjoint mask, sumcheck, shared opening, Akita]
---

# How cheaply can an ordinary opening serve an image with negacyclic shifts?

Consider the [relative score equation](I0302-integer-image.md). It needs a product by a fixed image T and a negacyclic matrix A times the packed difference of the gaps. The latter term is dense in ordinary coefficient coordinates. Compare [Akita's native shift check](https://layerzero-labs.github.io/akita/how/verifying/terminal.html), the [reduction of ring equations](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/book/src/how/proving/ring-relation-checking.md) and [low-rank representations of circulant matrices](https://arxiv.org/abs/2205.04335). The calculation here is an application reduction using only ordinary Akita evaluations.

## One point for both panels

Let D=2ⁿ. Use μ, an ordinary multilinear mask on the ρ image rows, padded to a power of two. Use t on the D output coefficients. To check a fixed error vector require a nonzero error to induce a nonzero polynomial in the independent mask variables. Draw them only after the residual is fixed. After contracting μ, write Tₚⱼₐ for column j of an input panel p at coefficient a. Store A in another panel with j indexing the packed gap words. Use a common power-of-two width C sufficient for this last panel, pad unused columns by zeros and put the m input features in ceil(m/C) panels. Define

    Fₐᵦ = tₐ₊ᵦ                   if a+b<D,
           −tₐ₊ᵦ₋D                otherwise,
    Hₚⱼ = Σₐ Tₚⱼₐ tₐ,           Jⱼᵦ = Σₐ Aⱼₐ Fₐᵦ.

The projected claim becomes Σⱼₚ Hₚⱼ xₚⱼ + Σⱼᵦ Jⱼᵦ gⱼᵦ = 0 for g=pack(Δd). Keep a separate public anchor when scores are rounded. Require authentic input and gap reads. Zero padding of g must take place after subtraction on active rows.

1. Use a quadratic sumcheck on j. At the common column point q separate the input part into a scalar L before the next reduction. Verify its counterpart with a quadratic sumcheck over b. This needs g(q,v) and a claim for J(q,v) at a new point v.
2. With xₚ(q) and the claims fixed, take a fresh coefficient for the comparison of L and J(q,v). The former uses Σₚ xₚ(q) Tₚ(q,a) against tₐ. The latter uses A(q,a) against kₐ=Σᵦ eq(v,b) Fₐᵦ by F2142. The verifier can compute xₚ(q) directly for public x. Other settings require authenticated values.
3. Batch the two dot products in a quadratic sumcheck on a. The terminal at u needs Tₚ(q,u), A(q,u), t(u) and k(u). All T and A polynomials now use one point (μ's coordinates,q,u). Reconstruct full-field coefficients from fixed digit planes, with any offset and padding included in this equation. Authenticate the registration independently. Multiple application slots need their own claims or another explicit reduction.

## A two-state verifier

Write each of the three masks as a product of two-entry factors on successive bits. Equality factors are (1−uᵢ,uᵢ) and (1−vᵢ,vᵢ). The factors of t may be arbitrary. The verifier needs

    k(u) = Σₐᵦ eq(u,a) eq(v,b) Fₐᵦ.

For one bit take x,y for its two input factors and (t₀,t₁) for the output. Put P=x₀y₀, Q=x₀y₁+x₁y₀, R=x₁y₁. Entries in the left column below have outgoing carry zero, entries in the right column have outgoing carry one. Multiply these matrices in low-to-high order between (1,0) and (1,−1)ᵀ.

    [ P t₀+Q t₁      R t₀     ]
    [ P t₁           Q t₀+R t₁ ]

The last sign is the negacyclic wrap. The calculation takes n steps even if the output mask is evaluated at zero or at a Boolean point. The same recurrence can tabulate every kₐ in linear work by fixing successive bits of a and branching on both choices. The sum of the numbers of branch transitions over depths is 2D−2.

## What it costs the prover

For tᵢ=rⁱ define J_b=Σₐ Aₐ Fₐᵦ within one ring. Starting at the dot product J₀, advance by

    J_{b+1} = r J_b − (1+rᴰ) A_{D−1−b}.

A general equality mask can instead use n two-tap filters. Indeed with the signed reverse array a(i)=A_{−i}, extended by a(i+D)=−a(i), one has J_b=Σᵢ tᵢ a(b−i). Factor the polynomial of t into short filters at strides 1,2,4,… . For a mixed radix power mask group the bits and use consecutive factors (1,r,r²,…,r^{k−1}) on each radix-k digit with its own independent r. A filter on a reversed stream at stride d satisfies

    W(i) = a(i) + r W(i+d) − rᵏ a(i+kd).

One initial direct window per residue modulo d costs kd≤D terms. Extend the stream with the required negated copies before the sweep. No division is needed. The first formula and the filter formula use opposite directions of the source index.

A nonzero fixed coefficient vector has distinct monomials under the independent power variables. For D=2048 the degree sum is 2047 for a single power mask, 37 for powers grouped as (16,16,8) and 11 for the ordinary multilinear test. The degree of μ and all reductions still have to be added. The bit factors of each power window are (1,r^{2ⁱ}) with i counted within that window. Reducing the arithmetic on the prover need not improve the combined security budget.

[Theorems F2135–F2142](../Akita/CarryMask.lean) and [axiom results](../../bench/akita-opening-chain/results/carry-mask/axioms.log) cover the scalar contraction, sign, geometric specialization, filter recurrences and transposition. They do not certify the complete transcript, image hardness or performance.
