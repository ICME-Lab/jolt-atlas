---
id: I0620
from: [I0001, I0170, I0522, I0586, I0601, I0611, I0619, F3504, F4016, F4019, F4022, O0036, O0325, E04423, E04424, E04425]
keywords: [Qwen3-0.6B, direction energy, residual, discrete radius, mixed moment, overlapping digits, integer inequality, predecessor, range plane]
---

# Can the 57 pairs of direction moments stay inside one spare range plane?

[Earlier Q10 work](../observations/O0036-reciprocals.md) removed 57 pairs of public normalization values per position. The [present proof](I0601-registered-row.md) checks a discrete first passing direction including a sparse predecessor witness. Its 21-byte minimum per stage includes a divisor, energy N, mixed moment C and a short count. The product proof already measures N and C. The [hidden head layout](I0619-dyadic-head.md) has room for 1,024 new word positions per time at the existing padded range width.

## Divide before lifting

Take the registered positive ladder point d with predecessor a, target squared radius R² and improvement z. Let E=4295·2⁴⁶. The nearest signed direction h has N=Σh² and C=Σh(x−dh). For t positive set f(t)=floor((E−1)/t). Consider four nonnegative slacks

    Q = cap²−N
    V = d(R²−N)−2C−f(d)−1
    W = (2d−a)N+2C−aR²+f(a)+z
    J = z−1−W.

Use W only for a>0. Use J only for z>0 on the nonempty jump branch to force the unadjusted score at a to be nonpositive. The zero predecessor passes the strict prior requirement since E>0 and has no jumps. Bind z to the original column changes. The other direction digits and registered model tests are unchanged. Check the field equation for V separately from the equation for

    V+W = (d−a)(N+R²)+f(a)−f(d)−1+z.

Neither original score needs to fit a single field element. For N replace the public check with the first slack. Then use the resulting norm bound and the signed rounding error to bound C. Can the new modular tests imply all the hypotheses of the [registered crossing](../Akita/RegisteredRow.lean), while preserving every genuine certificate?

## Pack one plane

Use two unsigned words Q₀+uQ₁, where u is 65536 for d≤2³², 512 for 2³²<d≤2³⁶ and 64 for larger d. For V,W,J use four unsigned words at weights 1, 2¹⁶, 2³² and 2⁴⁴. These intervals overlap. The decoding need only imply the inequalities for the underlying integers. An honest encoder can use one deterministic decomposition. The total is 798 range positions, less than one plane. Recheck trace, transcript, proof length and memory before taking the saving.

Bind the two product identities to linear reads of the new words. The two remaining checks are affine. Compare deriving the lowest words with a small extra draw for the two affine equations. Keep the public band and stride for the transpose of the direction update. A compact code for these and the presence of sparse jumps can fit in three bytes. Count any wide upper digits, exact exceptional support and native opening differences separately. The old authenticated transcripts and the new domains need independent verification on the same histories.

## The unused tail is large enough

[DirectionSlack](../Akita/DirectionSlack.lean) proves both the modular lift and honest converse conditional on the registered update and moment equations. In [the head test](../observations/O0326-hidden-heads.md) the first 672 channels carry rotary data in twelve physical word planes. The remaining 352 channels of all twelve planes already have range membership. Put the ten Q,V,W words at column 672+s of planes 0–9 and the four J words at 736+s of planes 0–3. Use four of the seven existing head products at 672+s. No new range or trace plane is necessary.

For the two existing tags x,2y on N,C, draw distinct b,c for the predecessor and jump equations. Both are masked by the public row. Set u=x−dy+(d−a)b. Fold the four slacks against u, y+b, b+c and c. The [joint equation and transpose](../Akita/SlackFold.lean) include the known right factors. The fourth left terminal reads J at the second strip with the interpolation weight of the first. The rise in challenge count comes from two tags per stage. The 18 [control histories](../../bench/akita-opening-chain/results/qwen3-packet/direction-slack.csv) cover four jump occurrences counting repeats and miss the base and highest regions.

[Run 76](../observations/O0327-direction-slack.md) realizes the identical product count with no extra application bytes. The vector's residual records shrink by 1,050,623 bytes. The three-worker reader spends a little more time evaluating the public coefficients. A remaining cost is the three-byte ladder representation itself and the wide digits. On this example the gate tails and [vocabulary corrections](I0621-two-tails.md) are each more than five times the remaining direction cost.
