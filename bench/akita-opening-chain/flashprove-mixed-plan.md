# Research plan for FlashProve with Akita fp64

Goal: preserve integer inference and the FlashProve model argument with
cubic challenges K, then use Akita's quadratic field L for the PCS.
F is fp64, K = F[u]/(u³−u−1), L = F[b]/(b²−2). Target about 120 bits
for the composed argument. The field choices are candidates.

## Current priorities

Development uses clear proofs. The [qa comparison](flashprove-mixed-qa.md)
verified three reductions on synthetic tables. Use Direct as the baseline.
Integrate the original FlashProve segment path first. The verifier's
[doorH](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/verifier/src/vf_subproof_segment.h#L326)
constructs a ReqEquation consumed by close(eq) in G, A and H. Start with
one G segment. Keep the source claim generation and check the emitted
equation against the original consumer before replacing it. Bind Akita
commitments at the original commit points before dependent challenges.
Adapt both field backends and the prover counterpart. Check that the
unmasked variant accounts for every slot and constant. Preserve the
batch count checks. Do not accept an equation supplied by the prover.
Test the shared boundary on A and H, including reused commitments and
the separate weight obligations. The matrix cases below are regression
coverage and diagnostics. They do not require independent implementations
of the model arguments.

Performance research runs alongside clear development. Start with the
[shared qa measurements](results/qa-mixed.log). Joint Direct spent
116.977 of 129.783 ms in opening, about 90.1% of reduction plus opening.
Even eliminating reduction would give only 1.11x on that measured slice.
This is a single small CPU run. Re-profile at each change of scale.

| Question | Controlled comparison | Record |
|---|---|---|
| Can Akita amortize more openings? | Separate, joint Direct and compatible fold schedules on identical claims. First reuse qa and then add U3. | Commit, root, recursive and terminal time, authenticated evaluations, bytes and soundness cost. |
| Can we eliminate whole passes? | Materialized coefficients versus tiled projection fused with the first sumcheck round, keeping challenges in order. | Table reads, peak memory, transfers and wall time for qa then af and as. |
| Which cubic implementation wins? | Compare immediate and delayed reduction for the same cubic polynomial after deriving accumulator bounds. | Arithmetic parity, register use, occupancy and complete round time. |
| Can verification scale with reuse? | Split fixed public preprocessing from reader-specific column generation and PCS verification. | Cold and warm verifier latency, cache size and invalidation when seeds change. |

[Full shapes](flashprove-bc.md) put about 80% of distinct packed cells
in af and as. [Existing A40 timings](flashprove-smallness.md) cover
isolated kernels. Recheck projection and lookup together in a G/A pair
before ranking GPU bottlenecks. For each candidate keep hardware,
inputs, outputs, commitment ownership and security budget comparable.
Report warmup, repetitions, median and spread. Separate setup, inference,
proving and verification. Include host transfers and synchronization in
end-to-end time. Reject changes that alter integer logits, exclude a
claim or move online work into unreported preprocessing.

Privacy research proceeds independently. Track exposure of round messages,
projected claims, opening values, folds and terminal witnesses. Compare
FlashProve masks and Whiteout with Akita's opening requirements. The
[Whiteout control](whiteout-ga.md) uses a different field configuration.
A hiding design is not a prerequisite for clear development. Use public or
synthetic fixtures and label all clear measurements accordingly.

[Host controls](flashprove-ext2.md) cover PSC headers and a single clear
multilinear evaluation in 40 examples. The [Akita tensor reduction](https://eprint.iacr.org/2026/1983)
in §3.7 uses one extension on both sides. Neither result establishes the
following generalization. Start with fixed commitments and a claim fixed
before any reduction randomness. Test on clear synthetic data only.

## 1. Identify the actual statement at the boundary

Trace the [final BAT-sigma](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L502)
from prover to verifier and extract a coefficient oracle for each committed
base table. Keep constants and use clear slot values. Map masks separately for privacy research. Expand K-valued
witnesses into three committed base coordinates using the multiplication
matrix for u³=u+1. Authenticate the layout before coefficients are drawn.
Preserve shared commitments across G and A and request sealing for weights.
Require equality to the original aggregate on random tables and each
basis vector of small fixtures. Do not assume the terminal weight is eq.

## 2. Compare two reductions on one arbitrary coefficient table

For w in the Boolean n-cube write the claim as
t = sum_w (a_0(w) x(w) + a_1(w) y(w)) over K, with x,y in F,
a_j = sum_i u^i a_ij and i in {0,1,2}. Akita packs g = x + b y.
First check that this pairing matches the actual ring layout. Use
multilinear extensions of the Boolean factors in each sumcheck.

### One packed evaluation

Send six L partials P_ij = sum_w a_ij(w) g(w). Check each coordinate
t_i = coord_0(P_i0) + coord_1(P_i1). After binding all partials, combine
them with fresh L weights (one fixed to 1 and five independent uniform).
A degree-two sumcheck on the combined weight times g ends at g(ρ).
For a false t passing the coordinate check at least one partial is wrong.
The ideal local error is at most (1+2n)/|L| assuming a binding terminal
opening. Single-table payload before masking is 96 bytes of partials.
If a_0 and a_1 share a common K-valued tail factor, try the smaller
[rectangular reduction](flashprove-ext2.md#mixed-field-tensor-reduction-for-one-base-table).

### Two packed evaluations

After fixing t, choose a random F-linear projection π from K to L with
basis images (1,λ,μ), λ and μ uniform independent in L. Set C_j=π(a_j).
On the Boolean cube, conjugation fixes F and negates b, so

    π(t) = sum_w A(w) g(w) + B(w) conjugate(g(w))
    A = (C_0 + C_1/b)/2,   B = (C_0 − C_1/b)/2.

One degree-two sumcheck covers both products without sending those
partials. Its terminal checks use g(ρ) and conjugate(g(conjugate(ρ))).
Conjugating g(ρ) alone is generally wrong. The same ideal local bound
applies before charging both openings. Check whether Akita can share
the two points in one schedule. Count authenticated outputs, transcript
bytes and disclosure even if the second opening is batched.

For both candidates compare to direct sums and the original Ext3
functional. Test wrong values, swapped limbs, cross-table cancellation,
altered partials and wrong conjugate points. Verify terminal coefficients
independently of the witness. Keep the final product identity explicit
when a factor vanishes. Never infer an opening by dividing by zero.

## 3. Decide whether verification stays succinct

Use the [segment inventory](flashprove-bc.md) and benchmark verifier work
against the original coefficient computation. For a product of public K
factors on disjoint bits, evaluate the Boolean multilinear extension by
lifting to K tensor_F L and projecting after multiplication. Overlapping
bits require multilinearization or a separate argument. Arbitrary public
tables may demand a linear scan. Record preprocessing versus online cost.

| Order | Source | Decisive check |
|---|---|---|
| 1 | Packed qa in G then A | Preserve geometric row and column factors, padding, signed digits and the same owner commitment at both uses. |
| 2 | U3 | Test irregular READ coefficients and cubic witness coordinates. Account for every revealed partial and terminal value. |
| 3 | ZZ and BZ | Include TIE, READ, lookup and digit terms with their actual index maps. |
| 4 | Shared weights | Preserve pending clear rows, table authentication and reuse across requests. Measure verifier cost for arbitrary row weights. |

A fast prover with a verifier that must scan the witness fails this gate.
If generic weights are expensive, compare the existing row/column
reduction and ordinary quadratic openings. Prefer the simplest route
that preserves both succinctness and the original statement.

## 4. Authenticate and price the complete path

- Start with one real Akita commitment and packed claim. Check the selected
  fold method, ring permutation, zero coordinates, padding and binding to
  the same base witness. Replace ordinary EOR only when its output type and
  schedule match. Test a wrong commitment, wrong layout and changed point.
- Bind field polynomials, table owners, lengths and the full
  statement before batching. Inventory leakage before reusing hidden
  model data. A projection can reveal information even if the final sum
  is masked. Prove a hiding argument or explicitly restrict the claim.
- Budget model challenges, mixed reductions, Akita folds, sampling,
  repeated segments and Fiat–Shamir under one stated security model.
  With n=24, 25 independent invocations charged by a union bound give
  1225/|L| (about 2^−117.74) for this term alone. This bound does not
  certify 120 bits. Investigate sharing one challenge point across
  compatible tables with fresh random batching, or price extra work.
  Count remaining terminal openings separately. No independence between
  failures is required for the union bound.
- After one clear fixture verifies end-to-end, replay a full G and A pair,
  then all segments including the output head. Require identical integer
  intermediates, logits and tokens on the same weights and inputs.
  Compare CPU and CUDA separately. Time coefficient generation, partials,
  sumcheck, PCS and verification. Record peak memory, proof bytes, hash
  draws and opening count. Compare against Ext2 throughout on the same
  statement and security assumptions. The current cubic CPU prototype
  uses individual reductions and is not a GPU forecast.
