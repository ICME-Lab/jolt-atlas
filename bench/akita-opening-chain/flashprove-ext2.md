# FlashProve PSC over the Akita field

Run from this directory with Python 3 and clang++ (C++20).

    python3 -u research/psc-fields.py ../../../FlashProve ../../../akita-cuda

[Run output](results/flashprove-ext2.log) on Apple M3 Pro, Homebrew clang 19.1.7, -O3.
FlashProve revision 9e2bdd8ff5bf9c62f18263d7dac189b0400b260c.
Akita fp64.cuh SHA256 9d86af6fd2e5940d96dfbe534ba09cf572f25fc7f87e4bb88a3c583fdb46d24f.
The runner copies blocks into temporary directories. BLK_FIELD=2 selects
the upstream build branch. The experimental public configuration uses
a distinct field tag. No production wire compatibility is claimed.

## What carries over

For p = 2^64 − 59, p mod 8 = 5, so 2 is a quadratic nonresidue.
Use u² = 2, inverse (a − bu)/(a² − 2b²), two canonical little-endian
words per element and independent rejection sampling per coordinate.
The extension degree changes storage and challenge space. The degree of
each round polynomial follows the summand and weights as before.

[Host comparison](research/psc-cross.cpp) uses blocks/engine/sumcheck_cpu.h
to supply rounds and blocks/iop/psc.h as the reference. For each field,
the original prover/hiding/psc_device.cuh scalar path agrees element by
element with that reference for EQ2, SUM2, SUM3, NODES, EQ and EQC
(first equality point coordinate zero for EQC). Each has five variables.
The original verifier/src/vf_sumcheck_psc.h checks the final affine
relation with known masks and slot assignments. All six changed targets
and 139 single-scalar increments fail the combined residual and end-value
checks in each field. These fixed coins test algebra. Separate upstream
chain tests exercise Fiat–Shamir. The overlay changes their random input
arity and expected length formulas to account for nonces.

| Two-table product | Goldilocks Ext3 ms | Akita Ext2 ms |
|---|---:|---:|
| 1,024 | 0.4928 | 0.3735 |
| 16,384 | 7.4803 | 5.9895 |
| 65,536 | 32.8850 | 26.7214 |

Median of nine after one warmup, timing round, bind and a checksum
evaluation over all rounds. Excludes setup, hashing, nonce search,
masking, PCS and CUDA. Both prime and arithmetic implementation change.
Full-field pseudorandom inputs differ across builds. No model was run.

## Error accounting

[Plan](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/numbers/plan.h#L385)
checks each round including sampling error and work. Even 1/p² exceeds
2^−128. At 120 bits without work a d/p² term alone allows integer d at
most 255. The product tree and both BATT suites (five cases each) pass
at 120. The tree has 21 elements plus 32 bytes, hence 536 → 368 bytes.
The 736 low/high bit changes and both length changes are rejected.

At 128 without work the first epsilon fails admission. With five bits
of FIELD/REQUEST work the tree passes at 464 bytes including 12 nonces.
BATT case 1 accepts a bit change at offset 101 of 104 inside its last
eight-byte nonce. A second valid nonce can select another valid point
for an honest claim. The runner retains this counterexample to universal
byte rejection separately from the 120-bit tests. It does not establish
acceptance of a false statement.

## Remaining work for a 120-bit target

The [segment counts](flashprove-bc.md) give a partial union bound
578,705,664/p² ≈ 2^−98.9 for the Q contributions alone. This is an
upper bound on one error contribution, not an attack or a measured
security level. The original [chi powers](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L502)
also cover NCm. A lower target alone leaves that gap.

Candidate for the final BAT-sigma only. Pad NCm to a multiple of 128
before appending Q. If the total fits 128 × 512 × 512, index each
equation by a unique triple and use a_i b_j c_k with three independent
uniform vectors drawn after binding every residual. This costs 1,152
extension draws per segment. It preserves a separate 128-wide factor.
For any fixed nonzero residual vector the polynomial has distinct
monomials and total degree three. Schwartz–Zippel gives at most 3/p²,
or 75/p² ≈ 2^−121.77 across 25 segments under ideal draws. Check actual
NCm and row contractions, hiding, transcript costs and the changed
linear interface before adopting it. This budget excludes other rounds,
PCS and Fiat–Shamir. Audit high-degree lookup shifts and batching too.

The production path runs through prover/hiding/sumcheck_door.cuh and
verifier/src/vf_sumcheck_attention.h or vf_subproof_engine.h. Keep
pscRow symbolic through the Akita opening. Port vf_common.h arithmetic,
the channel and packed kernels together. FK2 in pt_field.h still uses FK,
pt_gram.cuh assumes 24/40-byte packets and lazy_gl64.cuh uses Goldilocks
reduction. The Reed–Solomon transform in transform_groups_gl64.cuh is
outside the tested PSC path. Since v2(p² − 1) = 3, Ext2 lacks even a
primitive order-16 root. Keep the Akita PCS boundary explicit.

## Cubic control on Akita fp64

The same runner now also requires SymPy and builds akita3. See the
[three-way run](results/flashprove-akita3.log). For p = 2^64 − 59,
gcd(3,p−1) = 1 so cubing permutes Fp. In particular 10424191236436779544
cubed is 2 mod p. No choice of w makes X³ − w irreducible. SymPy verifies
X³ − X − 1 is irreducible. The overlay uses six base products and
reduces X³ to 1+X. It tests against schoolbook arithmetic and checks
inverses for 10,000 pairs. The three-word sampler, byte layout, PSC and
BATT tests carry over. The 128-bit per-round checks pass without work
for these fixtures. The Q-only term above becomes about 2^−162.9.

At 65,536 rows the medians were 33.1866 ms (Goldilocks), 26.5277 ms
(Akita Ext2) and 72.7408 ms (Akita Ext3). The prototype reduces each
base product individually. The benchmark excludes the production field
paths in verifier/src/vf_common.h and prover/hiding/field.h that assume
X³ = 2, and all CUDA execution. No full-model result follows.

An Fp embedding from degree three into degree two would require 3 to
divide 2. Instead, for a committed base vector w and a fixed cubic
linear claim sum_i a_i w_i = t, expand each a_i and t on the cubic
basis. This yields three base linear claims on the same w. After binding
all claims, sample independent Ext2 weights for the second and third
and add them to the first. For a fixed nonzero residual triple, the
false acceptance probability is at most 1/p² under uniform draws.
For cubic witness entries, expand multiplication as a 3 by 3 base
matrix on committed coordinates. Both approaches require authenticated
coordinate layouts, mask handling and a reduction of the resulting
linear forms to supported Akita openings. In particular a projection of
a cubic multilinear evaluation vector need not be a multilinear
evaluation vector at any quadratic point. These steps remain untested.

## Mixed-field tensor reduction for one base table

[Akita §3.7 and Theorem 5.1](https://eprint.iacr.org/2026/1983)
use the same extension on both sides of the tensor reduction.
The following rectangular adaptation is our proposal. It replaces the
ordinary EOR input stage when that stage is scheduled. It preserves
the packed evaluation interface algebraically. See the
[verifier](https://github.com/LayerZero-Labs/akita/blob/5668262bcc0e8ddef005051fa66ad84255431294/crates/akita-verifier/src/stages/opening_claims/extension_claim.rs).

Let F be Akita fp64, K the cubic field and L the quadratic field with
basis (1,b). Fix a committed F table f(y,w), one head bit y, n tail bits w.
The claim is f(h,r)=v over K. Send S_y=f(y,r) in K and check
(1−h)S_0+hS_1=v. Expand S_y and eq(r,w) on the cubic basis, obtaining
s_uy and A_u(w) in F. For each of the three coordinates,

    s_u0 + b s_u1 = sum_w A_u(w) g(w),    g(w)=f(0,w)+b f(1,w).

After binding both partials, combine rows with (1,λ,μ) for fresh uniform
λ,μ in L. Run a degree-two L sumcheck on the combined multilinear weight
times g. At its random point ρ compute the weight without reading f.
Expand the product over i of

    (1−r_i) ⊗ (1−ρ_i) + r_i ⊗ ρ_i

in K tensor_F L as three L coordinates, then combine with (1,λ,μ).
This costs O(n) fixed-size tensor operations. Require a nonzero factor
and bind the remaining g(ρ) to the original commitment in Akita's packed
layout. This avoids a separate conversion sumcheck before ordinary EOR.

For a fixed false claim that passes recombination, some S_y is wrong.
The basis of L makes at least one row discrepancy nonzero. Random batching
misses with probability at most 1/|L|. Conditional on a false combined
claim, degree-two sumcheck adds at most 2n/|L| assuming independent
uniform draws and a valid terminal opening. This local interactive
bound excludes PCS error, Fiat–Shamir, other claims and all masking.
Clear partials can disclose witness information. A general FlashProve
linear functional also needs a succinct terminal weight evaluator.

Run python3 research/mixed-eor.py. [40 deterministic cases](results/mixed-eor.log)
compare direct and tensor evaluations, check quadratic interpolation,
and detect changed partials preserving v and changed packed terminals.
The test reads the table to simulate the terminal opening. It exercises
neither Akita commitments nor a transcript.
