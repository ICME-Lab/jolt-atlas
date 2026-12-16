---
id: I0471
from: [I0001, I0146, I0147, I0161, I0192, I0266, I0412, I0432, I0468, I0470, F0672, F1749, F3200, F3201, O0005, O0186, O0187, E03343, E03344, E03345, E03346, E03347, E03350]
keywords: [RMSNorm, low-bit gain, nonadjacent form, sparse high correction, Akita, weak opening, integer normalization, fixed precision, single residual, Qwen3-0.6B]
---

# Can a one-word normalization be both cheaper and more accurate?

[Guarding the old rule](I0470-guarded-norm.md) saves one range occurrence while preserving the exact outputs. Consider a new integer function instead. The old scalar reciprocal multiplies a large integer gain. If its error is magnified by both the full state and the gain, going from a 24-bit to a 16-bit denominator can be disastrous. Move the gain inside the reciprocal rounding and split off the costliest state terms.

## Integer rule

Keep Q10 states and Q10 gains. For a row i let Dᵢ=4Sᵢ+4295 where Sᵢ is its certified energy. The real target at coordinate j is Vᵢⱼ=64Xᵢⱼgⱼ/√Dᵢ in integer units. Use q=65437. Require the canonical split X=l+65536H through a 16-bit range and bounded public high part. Use an analogous signed source word and public correction for Y. Put

    fᵢ(p) = sign(p) floor((isqrt((2|p|)² div Dᵢ)+1)/2),
    rᵢ = 64q/√Dᵢ,      Cᵢⱼ = fᵢ(64q·65536Hᵢⱼgⱼ),
    Nᵢⱼ = lᵢⱼ Aᵢⱼ + Cᵢⱼ,      Yᵢⱼ = floor((Nᵢⱼ+32718)/q).

This is exact integer arithmetic once A is chosen. Dᵢ is 3 modulo 4. Sign ties in f use the displayed convention. C is zero at every zero high part. At |H|≤127 and |g|≤196608 its unsigned square fits in 128 bits. Compute the gains and reciprocal coefficients in either of two ways.

- Dense. Set sᵢ=fᵢ(64q·2²⁸) and Aᵢⱼ=floor((sᵢgⱼ+2²⁷)/2²⁸). Equal gain entries share coefficients. The intermediate signed product fits 64 bits since Dᵢ≥4295 and 64q/65<64431.
- Separable. Write gⱼ=Σₜ2ᵗdⱼₜ exactly and set Aᵢⱼ=Σₜfᵢ(64q·2ᵗ)dⱼₜ. For nonadjacent form let z start at g. Output 0 for even z, otherwise 2−(z mod 4). Subtract the digit and halve, until z vanishes. Digits lie in {−1,0,1}. A nonzero digit leaves an even next state. The extent and maximum mass are properties to check at registration.

## Accuracy and the causal bound

If |A−rg|≤e, then |N−qV|≤32768e+1/2. Only the bounded low state multiplies the dense coefficient error. At the last rounding |qY−N|≤32718. Dense double rounding admits e=20495/40960. The separated formula has e at most half the absolute digit mass, giving e=5/2 at mass five. Thus the respective worst-case local errors are below 0.751 and 1.753 integer units. There is no probabilistic assumption on rounding or on the input states. The reference uses the current quantized X and g. Propagation through later layers is a different question.

Since |64X/√D|≤32, the same hypotheses imply |N|<420000000000 prior to the quotient proof. Read just the virtual residual R=N+32718−qY in [0,q). The adjusted numerator N+32718−R−q·65536Hʸ has magnitude below 2⁴⁰ for |Hʸ|≤127. Apply [I0468](I0468-weak-division.md) to the signed Y source and use the combined Y in all later operations. Once integral it is the unique rounded output, with honest high part within the signed directory. The X high part must be canonical because the formula uses it separately.

[F3222–F3233](../Akita/SmallNorm.lean) and the [axiom audit](../../bench/akita-opening-chain/results/small-norm/axioms.log) give the small prime, width checks, integer reciprocal rule, approximation and magnitude implications, residual result and projected terminal. The causal order still requires the authenticated X, energy and gain before charging the bound to a weakly opened Y.

## Price the whole change

The [old normalizer](I0147-residual-product.md) had three early words and four ordinary range occurrences per site. This rule uses two early words X,Y and two range occurrences X,R. Use distinct ranges for the signed low code and the 65437 residual keys. Include both histograms or their tagged equivalent and all public high corrections. Fill padding with valid equations or check it separately within any partially used ring word.

At a terminal with separable weights pᵢqⱼ, keep A and its weights as one public matrix during the prover's inner product with X low. In the separable case the verifier evaluates ΣᵢⱼpᵢqⱼAᵢⱼ by contracting the row and column factors independently for each t. This charges one row scalar per occupied shift and one signed contribution per nonzero digit. Apply the correction C at its actual sparse addresses. The dense rule admits one analogous factor per distinct gain.

[O0188](../observations/O0188-small-norm.md) favors the nonadjacent rule for its verifier structure, with the dense variant as a higher-accuracy control. The reduction in root outputs is much larger than the change in estimated bytes. Compare a real prover, the full fixed-history logits and repeated use of the signed source in the rest of the model. The current evidence leaves actual application security and time open.
