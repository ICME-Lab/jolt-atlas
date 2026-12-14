---
id: I0145
from: [I0001, I0094, I0109, I0125, I0139, I0141, I0143, I0144, F0328, F0645, F0647, F0648, F0651, F0652, F0653, O0001, O0002]
keywords: [integer attention, Akita commitments, weighted lookup, LogUp-GKR, rational functions, head verification]
---

# Verifying integer attention for one head with two Akita commitments

The reference for shared inputs and output is [FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L304-L323). The reference feeds [the end of SF directly into SD](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L766-L779) to authenticate a hidden maximizing index. This experiment uses public winner positions and public Q,K,V. Its weighted rational lookup and the division of D into 16-bit halves address the Q10 case. See [the comparison with earlier implementations](I0148-existing-qa.md).

The next choice follows [measured quotients](I0144-quotient.md). First try one 1,024×128 head without making the verifier compute all pairs or disclosing probabilities, scores or remainders. Inputs are already normalized and rotated Q,K, together with V and the registered integer table. The output is the multilinear evaluation of rounded attention at a specified point. Identify which values must connect to the enclosing computation.

## Shared 16-bit table

- Use virtual scores from [Sable §6.4](https://arxiv.org/pdf/2611.14083#page=19). Publish a maximizing key position and denominator Z at each position. The verifier takes the dot product only with that key. Assign the fixed difference 63·2²⁰ to future positions. Since e(63)=0, they contribute nothing to Z or the output.
- Set U=⌊D/2¹⁶⌋ instead of splitting difference D at 2²⁰. The weight is e(min(63,⌊U/16⌋)). Check U and D−65536U against the same 65,536-row table. This prototype cannot handle D at or above 2³².
- Fix H=2N+Z−2ZA and derive J=2Z−1−H computationally. Check H,J against the same table. The denominator upper bound alone cannot guarantee they fit in 16 bits. Obtain rounded output A from a signed 16-bit low part and sparse public high corrections. Check integrality of the low part against the same table too.
- The first commitment covers eight U planes, one plane each for low A and H and one multiplicity table plane combining all range checks. Each plane holds 2¹⁷ signed 16-bit values. Weight the upper and lower table halves in 16-bit units. Range checks go beyond Akita’s parameter settings alone.

## Next challenges and second commitment

Draw row and column points after the first commitment. Let aₜ,b꜀ be the corresponding equality weights, dₜ independent row weights and η the combining challenge. The left side below is linear in the public and private output tables.

    Σₜ aₜ (Σ꜀ b꜀ Hₜ꜀ − Zₜ + 2Zₜ Σ꜀ b꜀ Aₜ꜀) + η Σₜ dₜ Zₜ
      = Σ_{t,s} e(min(63,Uₜₛ div 16)) (2aₜ Σ꜀ b꜀ Vₛ꜀ + ηdₜ)

Use weighted aggregation from [Logup*](https://opencryptology.org/2025/946). Denote the parenthesized term on the right by wₜₛ and fix Cᵥ=Σ_{U=v} wₜₛ in a second Akita commitment. Split each of the two extension field coefficients into four 16-bit parts and fit them into four planes. Draw fresh challenges μ and z. With mᵥ counting occurrences of every value, one rational function check suffices.

    Σ_{x∈range checks} 1/(z−x) + μ Σ_{t,s} wₜₛ/(z−Uₜₛ)
      = Σᵥ (mᵥ+μ Cᵥ)/(z−v)

The range check sum includes U. Even repeated invalid values cannot cancel in the constant term in μ because their count is below the field characteristic. This check remains necessary even when all weight coefficients vanish.

## Order and cost

Use fraction addition from [LogUp-GKR](https://opencryptology.org/2023/1284). Move the entire equation to the left and require a zero root numerator and nonzero denominator. Run sumcheck layer by layer on the relation from two child fractions to their parent, then reduce to one point with independent coefficients after receiving child openings. The final leaves read all tables at shared coordinates. For remainder evaluation use [F0651](../Akita/Quotient.lean) and keep a single weighted prefix sum of keys. The verifier never constructs scores for every pair. Combine numerator and denominator endpoints, output rounding, the denominator sum and the external output evaluation into linear forms. A final quadratic sumcheck moves all 15 planes to one point.

Bind the verified output evaluation to the point and value actually required by the enclosing computation. A standalone head proof cannot establish model inference. Generating Q,K,V, hiding with masks and overall security after noninteractive conversion remain separate issues. In particular, even after removing quadratic verification work, the fraction tree the prover generates in the extension field is quadratic.

## Checks performed

[Lean F0655–F0668](../Akita/Poles.lean) check integer splitting, the output equation, fraction tree numerators and denominators, residues at poles and weight mixing. Only when committed tables and weights are fixed and at least one residue is wrong does the degree after clearing denominators give a false acceptance probability of at most 2,555,904/q for this rational equation. With q=(2⁶⁴−59)² this corresponds to about 106.7 bits. It cannot serve as an overall guarantee covering sumcheck, multiple heads, Fiat–Shamir and PCS.

See the [independently reproducible example and instructions](../../bench/akita-opening-chain/research/attention/README.md). We selected heads 0 and 15 in layers 0, 13 and 27 for p1024, pmax and wiki00. We verified all [18 proofs](../../bench/akita-opening-chain/results/attention/head.csv) in separate processes. Outputs reconstructed in integers matched reference values supplied only for proof generation. Verification rejected all 13 modifications, and generation stopped partway for nine inconsistent witnesses. The latter tests did not measure acceptance probability for dishonest proofs.

|One head|Minimum|Median|Maximum|
|---|---:|---:|---:|
|Proof B|91,188|91,371.5|91,628|
|Of which positions, denominators and high parts B|6,144|6,144|6,174|
|Of which Akita opening B|71,196|71,379.5|71,636|
|Generation wall time s|0.41|0.42|0.43|
|Verification wall time s|0.01|0.01|0.01|
|Generation peak B|293,701,440|295,511,776|298,125,440|
|Verification peak B|7,210,176|8,398,016|8,963,200|

These runs checked operation and scale on a Mac. Wall times are per process in 0.01-second increments. Public inputs add 1,572,928 bytes beyond the table and the Akita catalog is fixed. Of 524,800 width-128 dot products, the verifier computes 1,024 directly for the maxima. It also accumulates keys, takes dot products with Q, projects V and evaluates tables. The verifier obtains only one evaluation of A.

The current full proof leaves A undisclosed. Simply adding this procedure 448 times would add about 40.9 MB at the median without reducing the public projection volume. The same extrapolation gives about 109 seconds for fraction tree processing alone. Investigate how to read inputs from short commitments, share openings and trees across heads and maintain consistency with the final coefficients of the multiply-add check.
