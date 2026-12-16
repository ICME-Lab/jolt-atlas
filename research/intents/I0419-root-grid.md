---
id: I0419
from: [I0165, I0170, I0244, I0268, I0357, I0406, I0413, I0414, F0058, F0841, F0842, F0845, F0846, F1755, F2749, F2750, F2751, F2752, F2753, F2757, F2758, O0143, E02887, E02892, E02898, E02899, E02901, E02902]
keywords: [RMSNorm, rotary embedding, direct division, inverse image, square root, shared denominator, odd stride, virtual lookup, Akita]
---

# Can a chosen division grid also eliminate the RMS root and reciprocal witnesses?

In [the Q10 row proof](I0165-norm-rows.md) each 128-wide row needs twelve 16-bit tests for the root and reciprocal alone. An arbitrary high-precision division can instead need multiple high words per output. Choose the normalization function and the division certificate together. Use one table of preimages for the complete row, with the same two channel tests as [the attention grid](I0414-mass-grid.md).

## Integer rule

Take signed inputs |x|≤2²³, S=Σx², A=32S+4295, h=⌊√A⌋ and z=Kh where K=2ᵘ for 0≤u≤10. For a rotation output let N=ax+by using two coordinates with signed coefficients given by products of learned gains and public phases. For gains with f fractional bits, phases with p and an extra final shift e, set u=f+p+e−16. This uses the current Q10 tensor convention with h scaled by 64 relative to the RMS in input codes.

Use z directly outside [65536,2147450881]. Inside select the least m among powers of two from 1 through 16384 such that z≤1+131070m. Put

    q = 2m−1,   c = ⌊(z−65536+q−1)/(2q)⌋,
    M = 65536+(2c+1)q,   D = M inside, z outside,
    o = ⌊(2N+D)/(2D)⌋.

Keep the negative sign of each term inside the division. F2753 implies 0≤65535(M−z)<4z on the interior. Before the final round the absolute perturbation relative to division by z is below (4/65535)|N/z| when N≠0. The root floor and the initial gain and phase errors remain. The rule changes the computation relative to a rounded reciprocal.

## A directory of square intervals

Let P be the larger of M−2q and the previous band's upper endpoint. For m=1 that previous endpoint is 65535. Let

    L = 1+⌊P/K⌋,   U = 1+⌊M/K⌋,   r = M mod K,   d = U−L.

For fixed K enumerate (m,c,r,d) over the allowed powers, 0≤c<32768 and L<U. Discard the empty bins. F2800–F2803 and F2751 give the exact condition

    P < Kh ≤ M   iff   L² ≤ A < U².

This includes the strict lower boundary. F2807 allows U=(M+K−r)/K and L=U−d in the field. The denominator K is a public power of two, a unit. The typed row enforces the exact residues and the nonempty endpoints. Use signed offsets for all four words. Neither h nor a reciprocal needs a witness here.

Test A−L² and U²−1−A in [0,2⁴⁸) using two early words and one virtual word per difference. F2804–F2806 give both directions in the field of characteristic 2⁶⁴−59. At u≥8 both differences fit 32 bits, allowing one fewer early word and test on each side. A bound on A is still essential. The sum of squares must come from the bound input row.

## Two tests per channel

Commit one word H with 0≤H<65536. For X=N+(M−1)/2−Mo check a second word virtually,

    0 ≤ X − (M−65536+2c+1)H/65536 < 65536.

Put t=32768/m. F2808 shows that this has exactly the [F2757](../Akita/MassGrid.lean) high-digit relation because t(2m)=65536 and 2m is a unit. No t field is needed. F2811 gives h≥5|x|. A registered check |a|+|b|≤5·2²³ now gives |N|≤D·2²³ by F2809 and the inclusive honest result bound by F2812. Independently test the signed quotient in the proof. The [Q8/Q10](../observations/O0143-phase-gram.md) unmodified coefficient envelope is 25614336, within this assumption.

An interior row with 128 outputs takes 263 typed occurrences and 136 early words before padding and shared data. For u≥8 these become 261 and 134. The row directory has up to 272084 entries for the shifts examined. Also price shared tables, row selection, proof degrees, union tests and model openings. M is quadratic in m,c, and the squares are quartic. Materializing M with two early words and checking the identity is an alternative. Removing occurrences alone does not imply a faster proof.

## Total behavior and comparisons

For z<65536 or z>2147450881 certify the actual root using h²≤A<(h+1)² with the [usual row bounds](I0165-norm-rows.md). Verify the branch on z. With D=z the parity is public for u>0 and comes from the lowest root bit at u=0. Each channel checks X=N+⌊D/2⌋−Do and D−1−X with F2810. Both are single 16-bit reads on a small row. Three words per distance suffice above the directory. Here |N|≤2⁴⁹ follows from the coefficient sum and signed inputs, and D≤2³⁹ from F2811. A public sparse branch list reveals the branch. For hidden branch membership the selection and consistency work must also be charged. Work on rare rows cannot be suppressed on the basis of observed maxima.

[Lean](../Akita/RootGrid.lean) and [axioms](../../bench/akita-opening-chain/results/root-grid/axioms.log) establish the arithmetic steps conditional on the table, range checks and row bindings. They do not cover an entire proof system. The width 256 and partial rotation of the larger Qwen targets need different input-energy and coefficient bounds. The interval argument itself is independent of that width.
