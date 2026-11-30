# GPU-resident rewrite

The old Rust, shaders and tests were removed before this independently authored
implementation. FlashProve supplies execution ideas, not source or a different
PCS. Akita dependencies are test-only; production uses std and macOS frameworks.

## Execution

A `Program` records numerical kernels, transcript updates, challenge generation
and proof reductions. A helper never submits or waits. `flush` is the single
explicit submission/readback boundary; `execute` consumes a program through it.
A caller can finish a bounded streaming window while retaining GPU weights,
transcript and live claims. Retired allocations are freed only after completion.
A failed program is poisoned and cannot be reused. Output reads require explicit
handles and happen only after a successful status check.

The Qwen3 decoder body is written directly as embeddings, repeated RMSNorm,
GQA/QK normalization/RoPE/Softmax/PV, residual, RMSNorm, gated MLP and residual,
then final RMSNorm. Tile and layer callbacks delimit storage windows; they do
not create committed hidden-state boundaries. Output selection and reverse
proofs are separate unfinished work.

Inputs remain compact: K16 one-hot uses one address byte per 16 logical values,
balanced digits use signed bytes, activations use i32. Projection, activation,
rotary and PV remainders use 32-bit storage. Wider QK remainders and normalization
division remainders use u64; signed normalization quotients use i64. Field arrays
are allocated when field operations need them, not as a general tensor format.
Opaque metadata cannot be passed as a numeric tensor. No hidden-state
commitment is introduced to resolve fanout.

## Transcript and arithmetic

The independent overwrite-mode Keccak transcript reproduces Akita's session and
instance binding, field messages, bounded PoW, canonical LEB128 nonces and
fixed-budget rejection pools. Test references compare actual proof bytes and
challenges, not only successful round trips. Public SHAKE256PagedV1 setup uses
XOR absorption, a separate convention from the transcript, and matches native
page boundaries and prefix reuse.

Quadratic Sumcheck sends q0 and q2, reconstructs q1 from the current claim, then
samples and applies a resident challenge. Equal operand handles share a fold.
The final domain of at most 256 entries is folded in threadgroup memory through
all remaining rounds; wire format and transcript order are unchanged. Final
values remain handles for successor relations. This does not authenticate the
initial arrays or replace PCS terminal checks.

Ring images use six independently generated NTT primes and centered CRT
reconstruction. Balanced decomposition can feed the next ring image without
CPU readback. This does not yet implement Akita's full commitment payload or
opening protocol.

## Complete proof requirements

1. Execute the fixed model, producing compact lookup/range addresses. Commit
   only required witness columns, without hidden-state commitments for fanout.
2. Consume output claims in reverse model order. Bind all independently batched
   constraints after their claims and witnesses. Preserve the Sumcheck chain.
3. Group actual witness columns and opening points using admitted Akita
   schedules. Do not infer proof counts from a BitZ capacity limit.
4. Implement root/recursive payloads, responses, lifted relations, native
   Stage 1/2/3 and terminal equations with the original transcript semantics.
5. Stream proof windows without retaining the whole proof. An independent full
   verifier must close every claim before any full-proof result is reported.

Steps 2–5 remain incomplete. Projection reductions and basis-4/8 range leaves
now exist, but their outstanding input/remainder/image claims still need the
other producer relations and PCS authentication. Execution tests and standalone
reductions do not establish model proof soundness. There is no CPU proving fallback or substitute
PCS. Setup generation and raw ring-image timings are not full opening timings.

## Schedule observation

The retained public catalog has 39 entries. At a root, `input_witness_len` is
per polynomial, so total source length must include the polynomial count.
For 16 variables and one polynomial, 65,536 source values lead to a first
successor witness of 943,808 values (14.4 times larger). With 47 polynomials,
3,080,192 source values lead to 2,983,680 successor values (about 0.97 times).
For 20 variables and one polynomial, 1,048,576 values lead to 2,232,768 values.
Grouping changes how fixed recursive overhead is amortized. Multiplying a
singleton opening time by an estimated column count is not a valid whole-model
estimate. The earlier 1–3 hour prediction for 1,024 tokens is withdrawn.
Actual witness dimensions, opening-point groups and admitted schedules must be
counted before replacing that estimate.

## Resident range and projection reductions

The next implementation connects the existing quadratic driver to two required
relations without adding a CPU round controller:

- Equality-factored polynomial Sumcheck over one folded oracle. Store q1..qd,
  recover q0 = claim - tau*(q1+...+qd), and advance to q(r) without division.
  GPU split suffix tables require O(sqrt(N)) equality storage, not O(N).
  The basis-4/8 digit-range leaf applies this to the virtual image w(w+1).
  The final image evaluation must still be linked to committed w in Stage 2.
- Reverse fixed-point projection: at the claimed output point, bind the rounding
  remainder, reduce 2^fraction*(y - bias) + remainder to an inner product of
  contracted input/weights, then pass the input evaluation to its producer.
  Weight evaluation is public; remainder evaluations must later be opened and
  range checked. No hidden-state commitment is introduced.

Point order is least-significant axis first, with output channels before rows
for row-major projection outputs. Every public shape, degree and grinding loss
must be bound by the caller's protocol descriptor before the reduction. A fresh
remainder evaluation is absorbed before the inner-product challenges. These
are reductions with outstanding authentication obligations, not complete PCS
or independently verifiable model proofs. Tests must compare coefficients,
challenges and terminal values to independently computed field equations and
native transcript replay, including Boolean/degenerate equality points.

### Checks and observations, 2026-11-30

A two-projection test passes one reduction's GPU input claim directly into the
preceding projection and submits once for both forward and reverse operations.
Its independent integer/field calculation includes nonzero biases, full-range
signed inputs, large field coordinates and non-power-of-two channel widths.
Changing the claimed final output makes the GPU consistency check reject.
This is not a substitute for an independent proof verifier: the remainder
claims are not authenticated or range-checked by this reduction alone.

Normalized factored coefficients and challenges are compared byte-for-byte with
native transcript replay for degrees 1, 2 and 4, including Boolean equality
anchors. A division-based normalization would fail at degenerate equality
factors; subtraction of the omitted constant needs no such exceptional path.
The digit-range test checks the MLE of the pointwise image w(w+1), rather than
incorrectly using w(r)(w(r)+1). This evaluation is the Stage-2 handoff.

At 2^20 entries the largest split suffix cache is 1,536 fields (24 KiB),
and retaining every round's suffix caches totals 5,115 fields (about 80 KiB).
A full equality table would be 16 MiB. The virtual image and its folded data
still require field storage; this equality-cache saving is not a claim that
Stage 1 as a whole needs only 80 KiB.

## Fused Stage-2 reduction

Implement the native cubic identity in one Sumcheck:

    gamma*S(r1) + relation_target
      = sum_x w(x)*R(x) + C(x)*w(x)*(w(x)+1)
    C(x) = eq(r1,x)*(gamma + rho*1_support(x)) on Boolean x.

R includes the public relation, compression and opening-consistency weights.
Support consists of the two scheduled compression-digit intervals, excluding
quotients and alignment. C is its full multilinear extension, not the product
of separately extended equality and support indicators. It must never be
materialized as an N-field table. For each bound prefix, compute the weighted
prefix mass of its interval intersection by a binary digit walk using O(log N)
resident prefix products. Split equality caches cover the remaining suffix.
The ordinary cubic wire omits the linear coefficient, unlike the factored
Stage-1 wire. After every draw, update the normalized claim, bound prefix
products and data folds on GPU. The resulting witness claim is the recursive
handoff; authenticating it and constructing R are still the fold driver's job.

## Catalog-bound root commitment

Read only the retained, trusted catalog in production, using a small std-only
reader. Public constructors select existing (variables, polynomial count) rows;
callers cannot construct altered profiles. Prepare overlapping public A/B/F
setup prefixes once. Pad partial source blocks as compact K16 addresses, form
A images, project to the native B coefficient blocks before outer decomposition,
assemble each dyadic B slice with per-polynomial zero suffixes, then apply B.
Compress the complete B stack in bit-major negative-binary order through the
current q128 32->16 ring ladder, yielding 16 fields (256 bytes). Retain required
GPU hints for opening, not CPU copies. These are current v169-policy dimensions;
archived v128-policy notes describe an older 16->8 ladder and are not authority.
Root commitment still needs the recursive opening driver before it proves any
evaluation. Resource limits may reject a trusted profile's large allocations;
this must not silently substitute a different security profile.

Stage 2 delays each fold until the next coefficient kernel consumes it. The
kernel reads the previous values, folds in registers and uses those values
for coefficient accumulation before writing them out for the following round.
Two alternating scratch buffers hold the shrinking operands and partial sums.
The final consistency kernel performs the last fold and emits the two terminal
evaluations. The compact original tables remain available for the opening.

The root compression quotients stay on the device. A cyclic product supplies
the sum of the low and high halves of the ordinary product. The stored
negacyclic image supplies their difference. Half of the difference between
the two images gives the quotient by X^D + 1. The test uses direct ordinary
polynomial multiplication to check both quotient vectors.
