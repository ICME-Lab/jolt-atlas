---
id: I0302
from: [I0001, I0009, I0010, I0021, I0039, I0049, I0059, I0085, I0086, I0119, I0121, I0133, I0142, I0235, I0236, I0257, I0265, I0266, I0278, I0296, I0301, F0058, F0189, F0190, F0639, F1664, F1666, F1668, O0111, O0120, E02435, E02436]
keywords: [integer residual, short kernel, Module-SIS, linear image, matrix preprocessing, greedy decoding, reference row, rounding residue, Akita]
---

# Can low-bit outputs let a fixed image replace the weights in an online proof?

The [mixed projections](../observations/O0120-orbit-prices.md) retain little request state. Producing them may still touch the entire model many times. Consider moving one map before all requests and using the actual integer computation to limit the relevant kernel. Start with a tall output matrix. Compare [Akita's elementary short-kernel argument](https://layerzero-labs.github.io/akita/foundations/pcs-and-binding.html#why-short-vectors-matter) and the preprocessed matrix equations of [VeriSimplePIR](https://www.usenix.org/system/files/usenixsecurity24-de-castro.pdf#page=5). The intended application here is a public integer computation with all polynomial commitments supplied by Akita.

## The order of operations

For W with n rows and m columns, pad and pack the n output coordinates into q=ceil(n/D) ring elements of degree below D. Use a public matrix A of ρ by q independent ring elements for this application, over the same base modulus p. Fix the coordinate order, zeros, representation of integers, seed and dimensions. At model registration compute Tⱼ=A pack(W[:,j]). Check or independently reproduce this derivation from the specified integer weights. Pin an Akita commitment to T and, where helpful, to the coefficient representation of A. Only the authenticated model registration can identify these images. The rest of the model may use its own ordinary weight openings.

For true integer inputs x and proposed outputs y compare

    A pack(y) = Σⱼ xⱼ Tⱼ.

By additivity this is the image of z=y−Wx being zero. A false equation gives a nonzero integer z with

    |zᵢ| ≤ |yᵢ| + Σⱼ |Wᵢⱼ| |xⱼ|.

Replace the right side by any certified bound, including the diameter of a common output interval if both outputs are known to lie there. A bound β with 2β<p ensures unique lifting. A successful false equality of the full image then exhibits a Module-SIS solution at the exact width, rank, modulus, dimension and norm of this application, provided the vectors can be extracted. No information-theoretic injectivity on this box is assumed.

Commit the trace and bind its relation to the intended request before reducing the image test with fresh randomness. In a product with many tokens the kernel argument concerns a single false integer column. One can apply an independent time projection afterwards. Reducing the original outputs to an extension-valued sum first and then asserting shortness of the projected residual would be unjustified. In a chain of equations one can take the first incorrect transition if its authentic inputs and the other restrictions needed for its bounds follow at that transition.

## A first maximum needs only relative scores

Let a=Wx be the vector of raw integer scores and let the procedure choose the first ID w maximizing floor((aᵢ+h)/s), for positive integer s and common integer h. Use a fixed reference row o chosen at registration. Define Δz by (Δz)ᵢ=zᵢ−zₒ. Use columns A pack(ΔW[:,j]) in T. Give each row a nonnegative gap dᵢ with dᵢ≥s for i<w and d_w<s. Write the strict-prefix adjustment as part of the gap. Check

    Σⱼ xⱼ Tⱼ + A pack(Δd) = 0,
    aₒ + dₒ + h + 1 ≡ 0 mod s.

The second equation can use just the reference weights modulo s with a bounded quotient. When s=1 it imposes no condition and the absolute winning score can be omitted. For the [rounded Q10 rule](I0085-greedy.md) use s=1024 and h=512. With divisor two and zero offset, scores (0,1) and (1,2) have identical differences and different winners. With d=(1,0) both pass the equality of differences for w=0. The latter fails the congruence.

If Δ(a+d)=0 as integers, aᵢ+dᵢ+h+1=(t+1)s for all i. The winner has quotient t and all earlier quotients are strictly smaller. Conversely take the correct t and set dᵢ=(t+1)s−1−h−aᵢ. If L≤aᵢ≤U, every honest gap is at most U−L+s−1. With an admitted gap cap G a false winner passing both tests gives the kernel witness

    Δ(a+d) ≠ 0,      ‖Δ(a+d)‖∞ ≤ U−L+G.

For the [unrounded 202048-way head](I0257-last-decision.md), the certified score bound is M=5120·2047·4096=42,928,701,440. The loser uses 37 bits plus a possible unit adjustment and the winner has gap zero. Thus G=2³⁷ and the kernel cap is 223,296,356,352. These bits, signed input constraints and the link to the actual final state still need verification. A different integer specification or a score-dependent offset changes these obligations. This construction does not prove the actual vocabulary multiplication in a setting that also needs absolute scores.

## Which work changes?

The logical table T has ρDm field elements, independent of the number of vocabulary rows at fixed rank. A uses ρDq field elements. The model-dependent product with x can be checked on T instead of W. This replaces a short integer table by a full-field table. Computing the prediction still needs the original semantics. The gap witness, its range proof and the cost of forming an adjoint mask on all rows survive. For tied embeddings such as the [Q10 setup](I0086-joint.md), retaining the existing weight check on a few input rows can be important. The image cannot reconstruct arbitrary rows.

Compare against authenticating all weights once across many recipients, the [representative method](I0133-certified-head.md), and ordinary [shared input projections](I0119-weight-basis.md). Price the first layer of the actual PCS, setup and proof sizes along with the number of source entries. The [Akita rank policy](https://layerzero-labs.github.io/akita/how/security.html) applies to specific checked matrix roles. Matching a row of its norm table alone does not give the altered application a security level.

[Theorems F2113–F2125](../Akita/IntegerImage.lean) and the [axiom checks](../../bench/akita-opening-chain/results/integer-image/axioms.log) cover the integer algebra and construction of the bounded vector conditional on the image equation and witness. Independently prove knowledge of the actual integers for this argument. Evaluation binding alone does not supply that extractor. Require extraction with the application matrix as public input, authentic setup and registration, an appropriate hardness assumption, reduction of the image comparisons, adaptive composition and Fiat–Shamir analysis. A failure in any of these requirements can invalidate the construction.
