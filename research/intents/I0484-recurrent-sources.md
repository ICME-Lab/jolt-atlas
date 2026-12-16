---
id: I0484
from: [I0392, I0472, I0473, I0475, I0482, I0483, F3258, F3292, F3293, F3294, F3299, F3300, O0132, O0188, O0196, E03440, E03443]
keywords: [Gated DeltaNet, committed source, signed coefficients, prime division, high correction, interleaving, Akita]
---

# Can one wider source absorb the highs of both recurrent reads?

The [scaled window](I0483-scaled-window.md) can certify a quotient without a range lookup. The common [prime recurrence](I0482-prime-innovation.md) can still require frequent high corrections at gain 16. Analyze both signed geometry and the size of the weak product on each actual root. A larger alphabet for honest values also permits a larger response after recomposition. The latter can invalidate integer lifting.

Use 24 or 30 recurrent layers, 32 simultaneous value heads of 128 channels and four sources per layer. Two are the signed codes for U and Y. The two remainder high digits have 47558 possible values apiece and can be centered. Their membership and both reconstructed low digits still need tests. Pack only channels with the same time and stage into each ambient vector. Run the [checkpoint](I0473-weak-checkpoint.md) argument before extracting the same-direction weak products. The further price of gates, inputs, lookup counts, padding and reduction messages is separate.

## Make the proof condition depend on the root

Use the [prime recurrence](I0482-prime-innovation.md) with D=2147483893, P=2⁶⁴−59 and |m|≤6400000·2³². The latter condition is a property of the true trajectory under [F3299's hypotheses](I0483-scaled-window.md). The honest quotient u satisfies |u|≤12800000. Split u=v+65536t. At width w take f=2^(w−16), with 127 and 255 in place of 128 and 256 for this screen. F3312 proves

    t = f floor((u+32768f)/(65536f))
    −32768f ≤ v < 32768f
    |t| ≤ H = f floor((12800000+32768f)/(65536f)).

The choices at widths 23 and 24 keep H within 255. No divisibility of t by f is needed for a dishonest split. Require a fixed and authenticated directory with |t|≤H, including all default zeros. No correction is needed on a genuine request whose entire code vector lies in the signed low interval. A plain signed declaration may be wider than the actual centered representable interval at a given digit count. Intersect both before checking honest encoding.

Let κ be a bound on the first norm of the challenge difference and B the infinity bound on its recomposed product with v. For a verified remainder 0≤r<D the equation is

    D v = m + 1073741946 − r − D·65536t   in the field.
    T = 6400000·2³² + 1073741946 + D·65536H.

F3313 bounds the right side by T without using v. Require κ²<D and κT+DB<P. F3314 applies the [orbit lemma](I0475-orbit-divisor.md). F3315 uses a possibly different triple κ,H,B on each stage of the [causal induction](I0483-scaled-window.md). All earlier reads use recombined values. The projected equality is assumed only after identifying the true prefix. The comparison does not assume suffix shortness of unextracted coefficients.

For a simultaneous set of 4096 channels, divide it into blocks of the ambient ring dimension. Within a block use the [interleaved](I0475-orbit-divisor.md) coefficient order of the challenge subring. Time and read direction must be fixed throughout a block. Any permutation required by the serialization and the reductions must be applied to every term. The [planner screen](../observations/O0199-recurrent-sources.md) verifies dimensions and arithmetic margins. It does not implement the alignment, check the complete prefix-reduction protocol or replace the weak extraction assumption.

See [RecurrentSources](../Akita/RecurrentSources.lean) and [axioms](../../bench/akita-opening-chain/results/recurrent-sources/axioms.log).
