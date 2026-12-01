# Metal component measurements

Latest correction: the earlier 9-bit transcript comparison used loss factor
256 for a quadratic relation. Native degree pricing uses loss 2 (2 work bits),
and native PCS Stage 2 uses degree/loss 3 (also 2 work bits). That stress case
does not establish that GPU execution is slower or PoW dominates production.
See "Degree-priced comparison and broader investigation" below.

Apple M3 Pro, 2026-11-29. Synthetic arithmetic inputs, not model proofs or
complete Akita openings. Each timed case has one warm-up and three repetitions;
the reported sample is the median by host wall time. Public-key setup is a
single measurement. GPU initialization (about 0.5 seconds) is separate.
No full-model memory or speed estimate follows from these numbers.

## Sumcheck: pending fold and next polynomial in one pass

`components.csv` is the original separate-submission implementation.
`components-fused.csv` combines dispatches in one command buffer.
`components-singlepass.csv` also combines folding and polynomial accumulation
in one shader pass, following FlashProve's `tsc_pairs` organization.
The current direct path uses the last implementation. GPU workspaces hold bound
field values only after compact digit/address inputs need materialization.

| Source | Elements | Original wall ms | Current wall ms | Original submissions | Current submissions |
|---|---:|---:|---:|---:|---:|
| field_direct | 16,384 | 7.996 | 6.691 | 43 | 15 |
| field_direct | 262,144 | 11.755 | 9.295 | 55 | 19 |
| field_direct | 1,048,576 | 26.539 | 23.151 | 61 | 21 |
| digits_direct | 16,384 | 6.920 | 3.752 | 40 | 15 |
| digits_direct | 262,144 | 10.678 | 8.907 | 52 | 19 |
| digits_direct | 1,048,576 | 28.161 | 23.443 | 58 | 21 |
| onehot_direct | 16,384 | 6.207 | 3.176 | 40 | 15 |
| onehot_direct | 262,144 | 8.835 | 5.060 | 52 | 19 |
| onehot_direct | 1,048,576 | 12.597 | 7.795 | 58 | 21 |

At 1,048,576 elements, one-hot arithmetic takes about 7.8 ms including submission,
source preparation, transcript work and terminal evaluation. GPU time is about
3.3 ms. Its source occupies 65,536 bytes, compared with 16,777,216 bytes for
field-valued input of the same logical length. These are source-buffer sizes,
not peak prover memory. This benchmark proves `sum b(x)^2`; it is not a complete
one-hot validity/opening protocol.

Submission fusion removes much of the host waiting. The additional single-pass
change reduces dispatches from 57 to 41 for this case but barely changes its
wall time. Do not attribute another large speedup to that change. Individual
small cases are noisy: the 16,384-element field case and the 262,144-element
field case vary across runs. Three samples do not establish a stable crossover.

The removed three-variable Gram path was substantially slower for large field
and digit inputs (about 63–64 ms versus 23 ms at 1,048,576 elements). It performs
exact 128-bit field cross products; FlashProve's specialized small-digit matrix
multiplication machinery has not been reproduced. It is not enabled by default.

## Inner Ajtai commitments

For degree 512, four output ring elements and a reusable transformed public key:

| Input digits | Wall ms | GPU ms | Public result bytes |
|---:|---:|---:|---:|
| 4,096 | 0.653 | 0.229 | 32768 |
| 16,384 | 1.028 | 0.556 | 32768 |
| 65,536 | 2.520 | 1.798 | 32768 |

These timings include source creation and public-result readback. They exclude
public-key transformation, which takes about 0.68–5.99 ms for these cases.
An inner commitment is not a full Akita commitment or opening.

## Counters and reproduction

`gpu_ms` sums Metal command-buffer GPU timestamps. `submit_wait_ms` is host time
inside submission/wait, including GPU execution; do not add the two columns.
`host_inspected_bytes` counts explicit host inspection of results in this crate,
not all memory traffic. `payload_bytes` counts Sumcheck round coefficients and
nonce slots, or inner-commitment public results. The original CSV mistakenly
reported zero for the standalone Sumcheck payload because those messages are
stored in the returned proof object, not the transcript argument string. Its
timing counters are unaffected. No complete PCS proof size is reported.

```sh
AKITA_GPU_MEASURE_DIR=/absolute/output/directory \
CARGO_TARGET_DIR="$PWD/model-specific-proving/target" \
cargo test --offline --manifest-path akita-gpu-prover/Cargo.toml \
  --lib measurements:: -- --ignored --nocapture
```

## Model arithmetic and reverse projection

The MLP component uses Qwen3-0.6B's public widths (1024 input/output, 3072
intermediate), with synthetic integer weights and a synthetic correction table.
It is not a checkpoint inference or a full Transformer proof. Setup/upload of
public weights and generation of the output evaluation claim are excluded.

| Component | Token rows | Original wall ms | Split-contraction wall ms |
|---|---:|---:|---:|
| Gated MLP execution | 64 | 44.154 | 44.102 |
| Down projection reverse reduction and Sumcheck | 64 | 287.788 | 6.533 |
| Gated MLP execution | 256 | 169.659 | 169.079 |
| Down projection reverse reduction and Sumcheck | 256 | 1247.719 | 6.867 |

The expensive original implementation regenerated each equality weight for each
feature and reduced the entire axis serially within one GPU thread. The replacement
uses Jolt's public equality evaluator for two factors, processes 128-wide partial
sums in parallel, applies the high factor once per partial and combines them on
GPU. Integer operands use Jolt's narrow field multiply. At 256 rows the current
preparation takes 4.105 ms; the whole reverse-projection component takes 6.867 ms.
There is no implication that the complete model became 182 times faster.

Matrix execution uses balanced byte decomposition with Metal mixed half-input,
float-accumulator SIMD-group multiplication. Each slab has 128 integer terms of
magnitude at most 128^2, so partial sums stay within float32's exact integer range.
Every slab is reconstructed into signed 128-bit integers before rescaling.
Zero digit planes are skipped uniformly within a SIMD group. Full-i32 cancellation
and non-aligned shapes are checked against independent i128 arithmetic.

Raw results are `measurements/model-arithmetic-original.csv` and
`measurements/model-arithmetic-split.csv`. These were measured before replacing
activation helper arrays with virtual views. They include neither authenticated
lookup proofs, complete range/PCS openings, Attention, nor normalization. These
missing parts must be included before assessing whole-model speed and memory.

## Opening/response preparation (2026-11-30)

These are required preparation components, not complete PCS openings. Source
construction and public parameter preparation are outside the measured interval.
The resident source has K=16, D=512 and 128 positions per block. Opening digits
use 4 bits and depth 33; response digits use 4 bits and depth 8. Parameters here
exercise the kernels and are not a claim that a complete catalog row was used.
One warm-up plus three samples; medians are selected by wall time.

| Logical one-hot entries | Opening preparation wall ms | GPU ms | Response preparation wall ms | GPU ms |
|---:|---:|---:|---:|---:|
| 262,144 | 2.017 | 0.997 | 0.981 | 0.221 |
| 1,048,576 | 2.618 | 1.536 | 1.341 | 0.497 |

Opening preparation includes per-block E folds, block contraction, scalar
extraction and native digit planes. Response preparation includes sparse ring
folding, coefficient-cap checks, exact integer norm reduction and digit planes.
The host inspects 20 and 28 bytes respectively, not private witness arrays.
For 1,048,576 logical entries the packed source is 65,536 bytes; retained
opening results are 409,600 bytes and retained response results 1,572,864 bytes.
These counts exclude temporary buffers and are not peak RAM or proof sizes.
Raw results: `measurements/opening-preparation.csv`.

## Compact commitment FFT scratch

The current implementation fuses source FFT and a tile of matrix products,
retaining only the reduced products in device memory. It no longer allocates
six residues for every logical one-hot entry. For a column tile of 32 and four
matrix rows, the partial-product buffer is one eighth of that former witness
FFT buffer. Other buffers remain; this is not an eightfold peak-memory claim.

The initial fixed tile of 32 reduced GPU parallelism for small batches and
regressed their latency. That attempt is kept in
`measurements/components-fused-commit.csv`. Public geometry now determines a
smaller tile when there are too few independent blocks. Results below use
D=512, four matrix rows and 128 columns; they include source creation and
readback of public inner-commitment results, with reused public keys.

| Logical entries | Signed digits wall ms | One-hot wall ms | One-hot source bytes |
|---:|---:|---:|---:|
| 65,536 | 2.470 | 2.073 | 4,096 |
| 262,144 | 8.214 | 6.577 | 16,384 |
| 1,048,576 | 30.314 | 23.735 | 65,536 |
| 4,194,304 | 115.956 | 91.922 | 262,144 |

These are inner commitments, not model proving times. The tile rule is a
geometry-based heuristic; no universally optimal schedule is claimed.
Raw results: `measurements/commit-batches.csv`.

## Integrated model correctness

A literal two-layer Qwen3-shaped test uses four query heads, two K/V heads,
head width two, hidden width four, a non-power-of-two MLP width of six, causal
query tiles and nontrivial RoPE constants. Every tile, layer boundary and final
normalization is compared with independent scalar integer execution. This tests
GQA routing, tile/head ordering and model composition, not real checkpoint
quality or a completed model proof. No model throughput is reported for it.

## Admitted K=16 root commitment

This measurement uses the actual Jolt `(8, 2)` catalog selected by
`AkitaPlan::standard`, one polynomial, and the native public setup seed. It
covers A, balanced T digits, sliced B and the complete compression ladder,
including ordinary-polynomial quotient witnesses. It is a root commitment
component, not recursive opening or model proving time. Sizes and ranks differ
from the synthetic four-row inner-commitment measurements above, so the times
must not be compared as before/after speedups.

| Logical entries | Root commitment wall ms | GPU ms | Public-key preparation ms | Retained result bytes |
|---:|---:|---:|---:|---:|
| 65,536 | 7.139 | 5.506 | 12.646 | 114,176 |
| 1,048,576 | 22.576 | 20.682 | 15.562 | 853,504 |

One warm-up and three samples; median selected by wall time. Key preparation
and source upload are excluded from root wall time and key preparation is shown
separately. The root path uses seven submissions and 30 dispatches. Host
inspection is a four-byte carry/error flag, not private witness arrays. Source
storage is 4,096 and 65,536 bytes respectively. Retained bytes include A images,
T digits, padded B inputs and images, compression bits/quotients and the terminal.
They exclude temporary buffers and public keys and are not peak memory or proof
size. Raw results: `measurements/admitted-root.csv`.

## Native recursive-witness construction and successor commitment

This component starts with a resident, already committed K=16 source, prepares
Z/E/T, builds consistency/A/B quotients, constructs the shared D product and F/H
compression material, assembles the complete numeric witness and commits it for
the following native fold. It uses the admitted `(8, 2)` schedule and the native
fold-challenge family, including its production weights. Challenge drawing and
public key preparation occur before the timed interval.

| Logical source entries | Total ms | Z/E/T ms | Group quotients ms | Remaining assembly ms | Next commitment ms |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 34.175 | 6.295 | 6.734 | 4.150 | 16.996 |
| 1,048,576 | 78.183 | 7.973 | 24.268 | 5.531 | 40.411 |

At 1,048,576 entries, recorded GPU time is 65.273 ms, submission/wait time is
75.126 ms and the padded packed successor source occupies 4,194,304 bytes. Host
inspection is 280 bytes of evaluations, integer norms and carry/error flags,
not private witness arrays. Public preparation of current/successor A/B,
compression and relation transforms takes 34.897 ms and is excluded from the
total above. GPU initialization, source upload and the initial root commitment
are also excluded. One warm-up and three samples; the table uses the sample
with median total wall time, and phase values belong to that same sample.

This is not a complete Akita opening or model proof. It excludes the full
transcript/grinding protocol, Stage-1/2/3 Sumchecks, terminal proof encoding and
verification. Buffer bytes are not peak RAM or proof size. Raw results are in
`measurements/recursive-witness.csv`.

## GPU-native transcript rewrite (2026-11-30)

This compares identical signed-digit square Sumchecks using the same native
Akita transcript and grinding plan. The baseline uses GPU arithmetic with the
previous CPU round controller (now test-only). The device path retains the
transcript, PoW, challenges and resident tail on GPU. All proof bytes match.

Times below include planning and execution, excluding the common input upload,
Metal library construction and warm-up. Three alternating measured samples
follow one warm-up pair. They are component timings on this MacBook, not model
proof times or evidence of whole-prover speedup. Native difficulty is 9 bits
from loss factor 256 and the exact field order.

| Elements | Host controller ms | GPU controller ms | Change | Submissions, host → GPU | GPU scratch |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 4.123 | 4.450 | +7.9% | 14 → 1 | 7,168 bytes |
| 262,144 | 6.518 | 7.306 | +12.1% | 18 → 1 | 147,456 bytes |
| 1,048,576 | 9.239 | 9.560 | +3.5% | 20 → 1 | 589,824 bytes |

The device route is currently slower. At 1,048,576 elements, median GPU time
increases from 3.583 ms to 8.927 ms while total time changes from 9.239 ms to
9.560 ms. Moving Keccak and PoW onto the GPU consumes the eliminated host wait.
This comparison does not isolate PoW from transcript or tail arithmetic. Lower
submission counts alone therefore do not establish a speed improvement.

Scratch is the two shared folding arenas plus the polynomial reduction buffer.
It excludes inputs, exported reductions, proof storage and Metal runtime memory.
Baseline scratch was not measured (blank in the raw CSV). Queuing more
Sumchecks of the same shape reuses this scratch; it does not duplicate it.

Raw samples: [device-program.csv](measurements/device-program.csv).
Reproduce only this component:

```sh
CARGO_TARGET_DIR="$PWD/model-specific-proving/target" cargo nextest run \
  --offline --manifest-path akita-gpu-prover/Cargo.toml --lib \
  --run-ignored ignored-only -E "test(measure_device_program)" --test-threads 1
```

## Why the device transcript is slower (2026-11-30)

This isolates the previous square-Sumcheck comparison, not a complete model or
PCS opening. The input is one signed-digit column and one quadratic term;
native grinding is 9 bits per round. The session, input and proof bytes are
identical across the four resident-tail cutoffs. Production still uses 512.

After one warm-up for each cutoff, three alternating samples give these median
execution times, including command encoding and synchronization:

| Elements | Tail 512 | Tail 128 | Tail 32 | Tail 1 (no resident rounds) |
|---:|---:|---:|---:|---:|
| 16,384 | 4.393 ms | 4.503 ms | 4.610 ms | 4.784 ms |
| 1,048,576 | 9.305 ms | 9.334 ms | 9.763 ms | 9.658 ms |

The larger resident tail is already useful. Merely splitting its rounds into
more dispatches does not remove the regression. All variants keep challenges
and witnesses on GPU and use one command-buffer submission.

A separate attribution run submits each kernel individually. This changes
scheduling and includes per-command GPU overhead, so it is not an exact additive
breakdown of the unsplit measurement. With tail 1 at 1,048,576 entries, the
recorded GPU durations sum to approximately 9.02 ms:

| Kernel category | GPU duration |
|---|---:|
| Round arithmetic and pending folds | 3.448 ms |
| PoW search | 4.317 ms |
| Accept winning nonce and derive challenge | 1.015 ms |
| Absorb polynomial messages | 0.123 ms |
| Polynomial reductions | 0.087 ms |
| Initialization, claim binding and terminal checks | 0.030 ms |

The hash/PoW path is the main added cost: the old GPU arithmetic alone took
about 3.58 ms. The new independent arithmetic attribution is about 3.45 ms,
while PoW plus accepting the winning nonce adds about 5.33 ms. Exact timing
ratios depend on scheduling, but the arithmetic has not grown enough to explain
the regression. Host wait was replaced by GPU hash latency.

Static causes in the current implementation:

- PoW uses one 128-thread group, with one complete Keccak state per candidate.
  It searches consecutive batches, reducing candidates and found flags with
  seven whole-group barriers per batch. This does not occupy the whole GPU.
- Transcript prepare/finish uses one GPU thread. Each live permutation holds
  25 u64 lanes and temporary arrays. Register spilling and 64-bit instruction
  lowering have not been measured and are not asserted as causes.
- The winning nonce's hash state is discarded and recomputed in finish before
  challenge extraction. Reusing that exact post-check state could avoid this
  duplicate permutation without changing the transcript.
- Choosing the least valid nonce reproduces Jolt prover bytes, but is not a
  verifier requirement. Jolt checks canonical encoding, the allowed nonce
  range and the hash predicate; its verifier does not check minimality. A new
  parallel search need not retain this additional ordering constraint, though
  it must preserve the native range and difficulty and be tested by replay.

### What FlashProve does differently

The following sources were read again at revision
`9e2bdd8ff5bf9c62f18263d7dac189b0400b260c`:

- [token_sumcheck.cuh](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/token_sumcheck.cuh)
  and [token_rounds.cuh](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/token_rounds.cuh):
  specialized quadratic q(0)/q-infinity accumulation, fused pending folds,
  warp reductions and cooperative resident blocks when there are enough terms.
  One term need not use multiple blocks, so that capability alone does not
  explain an advantage for this particular microbenchmark.
- [transcript_shell.cuh](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/transcript_shell.cuh)
  and [chain.h](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/chain/chain.h):
  the lent GPU stretch executes rounds without PoW. The closed-message fast
  path uses one BLAKE2b compression for a small message and challenge. The
  lane-based variant shares hashing across four lanes; the resident token
  path also has a single-thread transcript path. FlashProve is not uniformly
  a multi-lane transcript implementation.

Therefore copying GPU residency alone does not copy FlashProve's cost profile.
Akita's required PoW and Keccak remain; neither may be removed or replaced just
by copying FlashProve. The useful implementation direction is to parallelize
Akita's exact hash/search computation, retain its winning sponge state and use
SIMD reductions rather than whole-group barriers where appropriate. Quadratic
specialization is another absolute-speed opportunity, but both old and new
paths here used the same generic arithmetic, so it is not the cause of this
regression. No production optimization is adopted by this attribution run.

Raw data: [unsplit samples](measurements/device-bottlenecks.csv) and
[individually submitted kernels](measurements/device-dispatches.csv).
Reproduce with the ignored `measure_device_bottlenecks` unit test. All cutoff
and profiling controls are test-only; production has no added switch.

## Degree-priced comparison and broader investigation (2026-11-30)

### Correction to the PoW conclusion

The historical `plan(rounds, 8)` helper assigns loss factor `2^8 = 256`, which
requires 9 work bits in the exact Akita field. This was a stress case, not the
native price of a quadratic Sumcheck. Akita's `polynomial_identity_loss_factor`
returns the declared degree; Stage 1 adds the equality factor's degree, Stage 2
uses full degree 3, and direct physical-L2 uses its native degree. Degrees 2–3
price to 2 bits, and degrees 4–5 to 3 bits. No security target was lowered.

The earlier conclusion that PoW is the main production bottleneck was too broad.
It described the synthetic 9-bit case only. Both the stress result and its raw
values remain above, with this qualification. Component results are not complete
model or complete Akita opening performance.

The same signed-digit workload was rerun for degrees 2–5, with loss equal to the
degree, plus the old quadratic loss-256 case. Each pair uses identical input,
claim, session and native proof bytes, with one warm-up pair and three
alternating measured pairs. Times below include preparation and execution.

| Elements | Degree | Loss | Work bits | Host controller | GPU controller |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 2 | 2 | 2 | 5.107 ms | 3.296 ms |
| 16,384 | 2 | 256 | 9 | 3.938 ms | 5.688 ms |
| 16,384 | 3 | 3 | 2 | 2.922 ms | 2.250 ms |
| 16,384 | 4 | 4 | 3 | 3.017 ms | 2.237 ms |
| 16,384 | 5 | 5 | 3 | 2.886 ms | 2.348 ms |
| 1,048,576 | 2 | 2 | 2 | 7.316 ms | 5.904 ms |
| 1,048,576 | 2 | 256 | 9 | 8.766 ms | 9.528 ms |
| 1,048,576 | 3 | 3 | 2 | 7.963 ms | 6.875 ms |
| 1,048,576 | 4 | 4 | 3 | 8.887 ms | 7.621 ms |
| 1,048,576 | 5 | 5 | 3 | 9.931 ms | 8.651 ms |

At 1,048,576 elements, degree-priced quadratic execution is about 19% faster
with the GPU controller. Cubic through quintic cases are about 13–14% faster.
The stress case remains slower. The short-input measurements vary more between
cases; three samples do not establish a universal crossover or throughput.

### Actual native PCS work distribution

The admitted K16 `(8,2)` catalog was resolved for 16 and 20 variables and one
polynomial, then `derive_transcript_grinding_plan::<AkitaConfig>` was called on
its public opening layout. This creates metadata only, with no witness or proof.
A 24-variable singleton row was not present and is not extrapolated here.

For the 20-variable singleton plan:

| Site family | Work bits and count | Expected serial candidate hashes |
|---|---|---:|
| Stage-1 Sumcheck | 3 bits × 157; 2 bits × 34 | 1,392 |
| Stage-2 Sumcheck | 2 bits × 116 | 464 |
| Physical-L2 Sumcheck | 3 bits × 53 | 424 |
| Ring-switch alpha | 10 bits × 2; 7 bits × 4 | 2,560 |
| Other field/fold PoW sites combined | 1–6 bits | 472 |

These expectations are `count * 2^bits`, not measured elapsed times. They omit
bounded fold-response rejection, witness computation and all Sumcheck arithmetic.
The 360 low-difficulty Sumcheck rounds account for 2,280 expected serial hashes;
six ring-switch sites account for more expected hashes (2,560). Thus both query
count and difficulty matter. Treating every round as a 9-bit search distorts the
cost distribution. This is one PCS shape, not a whole Transformer model.

The current GPU searches 128 candidates before it can observe any success.
For independent success probability p, its expected candidate work is
`128 / (1 - (1-p)^128)`, ignoring the negligible final-budget truncation.
For 2 bits that is approximately 128 hashes versus serial expectation 4; for
3 bits it is 128 versus 8. This is 32x/16x more candidate work, not necessarily
32x/16x more time. Those 360 rounds therefore execute about 46,080 candidate
hashes in expectation under the current batching, although their serial
expectation is only 2,280. Minimum-nonce selection adds group reductions on top.
Low-difficulty sites need a latency-oriented mapping, not the same batch size as
rare, harder searches. Maximizing candidate throughput is not the same objective
as minimizing the next challenge's latency.

### New information from external implementations

- Team Keccak's [implementation overview](https://keccak.team/files/Keccak-implementation-3.2.pdf),
  sections 2.1 and 2.4, describes 32-bit even/odd bit interleaving and
  plane-oriented processing. This changes representation, not Keccak-f1600.
  Interleaved absorption, nonce injection, squeezing and canonical conversion
  must preserve the existing overwrite duplex byte-for-byte; SHA3 padding is
  not applicable to this transcript.
- [saltmill at 5ee91f57839feb407569163163cea48c04af5b11](https://github.com/ccashwell/saltmill/tree/5ee91f57839feb407569163163cea48c04af5b11)
  implements that representation in `src/kernels/keccak_bi_core.cl`, shared by
  its Metal wrapper. It uses one thread per candidate, constant-index rounds,
  32-bit rotations and atomic reporting of any successful candidate. Its input
  templates and CREATE address protocol cannot replace our transcript. The
  published M4 Max rates are large-batch throughput, not predictions for our
  M3 Pro's sequential low-difficulty searches. No code was imported.
- [Non-Full Sbox Linearization, CRYPTO 2017](https://www.iacr.org/archive/crypto2017/10401362/10401362.pdf),
  section 5.2, compared one thread per Keccak and one warp per Keccak, favoring
  the former for throughput on the tested NVIDIA device. This contradicts the
  idea that distributing one hash across a SIMD group is automatically better.
  Our latency objective is different, so cooperative hashing is a candidate,
  not an established win.
- [Metal Benchmarks at dc2adc640a1588246f4471d415aa6873cb6e3499](https://github.com/philipturner/metal-benchmarks/tree/dc2adc640a1588246f4471d415aa6873cb6e3499)
  reports instruction and register behavior on M1/M2. It informs hypotheses
  about expensive wide arithmetic, but is not a measurement of our M3 Pro or
  evidence that our compiled shader spills registers.
- Apple's [Metal counter guidance](https://developer.apple.com/videos/play/tech-talks/10001/)
  provides GPU-side boundary timestamps without requiring a CPU round trip.
  Counter support and sampling granularity must be queried on the actual device.

### What is still missing from the FlashProve execution pattern

The pinned FlashProve sources above show more than residency:

- Prefix `k_tsc_msg` combines reduction and transcript progression. We still
  dispatch round_sum, reduce, prepare, grind and finish separately (five ordered
  dispatches), although all are in one command buffer. Combining the endpoint
  can remove dispatch and intermediate-buffer dependencies without changing
  the native challenge order.
- Quadratic TSC accumulates q(0) and the leading coefficient, with compile-time
  forms and fused pending folds. Our generic polynomial convolution computes
  every coefficient. Ordinary native compression omits the linear coefficient,
  so computing it only to send the other coefficients is avoidable. Recovering
  it from the current claim requires retaining the final polynomial/PCS check;
  an early prover consistency assertion is not itself a verifier soundness
  condition. The normalized case must keep its native omitted-constant rules.
- FlashProve has scalar and four-lane transcript paths and cooperative resident
  blocks where its term count provides work. It does not imply that every
  small kernel should span the whole GPU. Its GPU stretch uses no-PoW rounds
  and a different hash/field; those protocol choices cannot just be copied.

### Measurement caveat discovered during this investigation

`native-hash-cost.csv` contains per-dispatch submissions, three samples per
configuration. In its low-difficulty phase, even unchanged arithmetic takes a
median about 9.99 ms, versus 3.75 ms in the later stress phase; the unsplit
workload's arithmetic baseline is around 3.47 ms. That attribution method
changes the execution regime substantially. GPU clock/load scheduling is a
plausible explanation but was not sampled, so it is not established as the
cause. Do not use these split timings to claim the production PoW percentage.
Use the unsplit comparisons above for speed conclusions. Accurate remaining
attribution needs GPU-side timestamps in the original command sequence.

The compiled resource queries report SIMD width 32 and maximum threadgroup
size 1,024 for all six inspected pipelines. Static shared memory is 12,288
bytes for round_sum, 2,048 for reduce, 1,536 for grind and 28,160 for the
resident tail. These figures do not report actual occupancy or register spills.

### Integrated implementation direction

Keep native equations, security pricing, Keccak and CPU-free challenge chaining.
Use degree-aware compressed polynomial arithmetic and one reduction/transcript
endpoint per prefix round. Keep the successful nonce's post-check sponge state
instead of replaying its hash. Use 32-bit interleaved Keccak as the first
well-supported representation candidate. Low-difficulty inline search should
minimize challenge latency; rare harder sites can use a wider independent
search kernel followed by a GPU continuation. Any winning in-range nonce is
valid: the native spec explicitly forbids requiring the first solution.

A wider search can write a separate winning-state buffer after claiming an
atomic flag, then let a later ordered dispatch consume it. Other search threads
only stop; they must not read an unfinished winner payload or wait for
unscheduled groups. The original input state must remain immutable until all
candidate threads finish. This avoids a global in-kernel barrier and preserves
GPU-only sequencing on Metal. Difficulty and candidate-budget caps remain native.

This is a combined design direction, not a claim that all components are already
implemented or that a whole-model speedup has been measured. Production code
was not changed during this investigation.

Raw evidence: [degree-priced comparison before fusion](measurements/degree-priced-before-fusion.csv),
[native plan entries](measurements/native-grinding-plans.csv),
[split attribution](measurements/native-hash-cost.csv), and
[compiled resources](measurements/pipeline-resources.csv).


## Fused native Sumcheck implementation

The investigation above led to the following production changes. Prefix rounds
now use round_sum plus one fused reduction/transcript/PoW/challenge kernel,
instead of five dispatches. The resident tail uses the same polynomial and
transcript helpers. SIMD reductions shuffle four field limbs and exchange four
SIMD-group partials per coefficient, rather than reducing 128 full polynomials
through shared-memory barriers. Quadratics compute only the two coefficients
needed by native compression: q0 and q2 for ordinary relations; q1 and q2 for
normalized relations. The omitted coefficient is recovered from the current
claim, without division by tau. As in native compressed Sumcheck, a false
quadratic claim must be rejected by the terminal relation check.

PoW uses SIMD ballots instead of a 64-bit minimum reduction, searches 32
candidates at low difficulty and 128 otherwise, and retains the successful
post-check sponge state. Nonce selection remains deterministic and byte-equal
to the native controller. Native security pricing, nonce caps, Keccak framing
and challenge extraction are unchanged. No CPU round trips were added.

### Paired before/after comparison

One warm-up followed by eight alternating pairs in the same process, with
1,048,576 input elements. Medians include the GPU wait. Each pair produced
identical native proof bytes. Both paths submitted one command buffer.

| Degree | Native loss | Before (ms) | After (ms) | Time reduction |
| --- | --- | --- | --- | --- |
| 2 | 2 | 6.172 | 4.624 | 25.1% |
| 2 | 256 (stress) | 9.810 | 8.199 | 16.4% |
| 3 | 3 | 6.806 | 6.058 | 11.0% |
| 4 | 4 | 7.886 | 7.345 | 6.9% |
| 5 | 5 | 8.946 | 8.588 | 4.0% |

Dispatches fell from 58 to 25. GPU medians for the ordinary quadratic fell
from 5.420 to 3.970 ms. The stress row is not the production degree price.
Raw samples: [paired comparison](measurements/paired-before-after.csv).
Reproduction: `python3 akita-gpu-prover/tests/support/compare-fusion.py` from
the repository checkout, without concurrent edits or Cargo jobs. The script
temporarily injects a test-only controller and restores the source files.
The baseline is commit `1a7b03d9a`; both endpoints were compiled into one test
process with the same buffers and protocol plan. This isolates the complete
round implementation, rather than comparing separate runs under different GPU
clock/load conditions. It does not establish a whole-model speedup.

### Representation and component selection

A bit-interleaved 32-bit Keccak candidate passed native transcript checks, but
had no reliable advantage over the smaller 64-bit implementation. Production
keeps 64-bit Keccak. The rejected candidate remains test-only, together with
an ignored benchmark comparing it, generic quadratic arithmetic and fixed
128-candidate PoW. Component GPU timings support compressed quadratic
arithmetic; the smaller PoW batch saves candidate work but has a small timing
effect. Several wall samples had approximately 8 ms of additional host wake-up
latency without a corresponding GPU increase. They are retained in the CSVs.

Raw samples: [selected implementation and variants](measurements/fused-variants.csv),
[initial representation comparison](measurements/fused-variants-before-selection.csv),
[separate baseline](measurements/degree-priced-immediate-baseline.csv), and
[selected degree-priced sweep](measurements/degree-priced-sumcheck.csv).
Use the paired comparison for before/after conclusions, not independent sweeps.
The complete PCS transcript and model proof remain unfinished.


Validation after selecting the 64-bit implementation: 64 tests passed on the
actual Metal device; 11 measurement tests were skipped. Formatting and
all-target Clippy with warnings denied passed. Coverage includes exact native
transcript bytes, mixed quadratic terms, normalized rounds with tau zero/one,
and rejection of false claims at the terminal relation.

## Independent replacement, 2026-11-30

All preceding sections describe the deleted implementation. The statement above
about the "current direct path" is historical and does not describe this rewrite.

`measurements/resident-rewrite-before-relations.csv` records the independent
replacement at `e3a74276e`, before the reductions added below. Device
creation and shader compilation are excluded. `record_ms` includes host command
recording and input uploads. `execute_ms` includes command encoding, submission,
completion wait and any requested readback. `gpu_ms` is command-buffer GPU time.
These are component tests on synthetic data, not a model proof or full PCS.
Sumcheck/ring tests use five measured trials after one warmup; model arithmetic
uses three measured trials after one warmup. Values below are column medians.

| Component | Record ms | Execute ms | GPU ms | Dispatches | Submissions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadratic Sumcheck, 1,048,576 entries, native loss 2 | 2.314 | 5.641 | 4.895 | 40 | 1 |
| Public setup + inner ring image + balanced digits, 1,048,576 logical entries | 0.948 | 46.020 | 44.960 | 5 | 1 |
| Cached-setup inner ring image + balanced digits, same input | 0.348 | 23.174 | 22.688 | 3 | 1 |
| Gated MLP, 64 rows, width 1,024, intermediate 3,072 | 3.710 | 12.248 | 11.411 | 4 | 1 |
| Gated MLP, 256 rows, same widths | 3.544 | 45.733 | 44.316 | 4 | 1 |
| RMSNorm, 64 rows, width 1,024 | 0.069 | 0.447 | 0.164 | 2 | 1 |
| RMSNorm, 256 rows, width 1,024 | 0.266 | 0.650 | 0.296 | 2 | 1 |
| Tiled Attention, 128 rows | 9.909 | 16.587 | 14.330 | 30 | 5 |
| Tiled Attention, 256 rows | 10.335 | 33.771 | 29.637 | 50 | 9 |

Attention uses width 1,024, 16 query heads, eight KV heads, head width 128,
Q/K RMSNorm, identity-valued public RoPE fixtures, causal masking and a synthetic
monotone Softmax table. All tile windows and the final projection submission are
included. Its record time is total elapsed time minus measured execution waits.
These inputs measure arithmetic, not real-checkpoint accuracy or proof speed.

`resident-rewrite-before-tail.csv` is the immediately preceding same-fixture
measurement: quadratic execution was 7.043 ms, GPU time 5.635 ms, 83 dispatches,
one submission. Sharing equal-operand folds and keeping the last eight rounds in
one threadgroup reduces execution by about 20%. The preparation-plus-execution
median sum changes from 9.557 ms to 7.955 ms, about 17%; this sum of separate
medians is not a paired end-to-end median. No model-wide speedup follows from it.
Ring timings are effectively unchanged. Retained earlier CSV snapshots document
writer-buffer and compact-remainder changes; their MLP fixtures differ, so they
must not be used for an arithmetic speedup ratio.

The MLP fixture now matches the historical `model-arithmetic-split.csv` dimensions,
inputs and separate up/gate/down matrices. Historical execution was 44.102 ms
for 64 rows and 169.079 ms for 256 rows; replacement execution is 12.248 ms and
45.733 ms. This is a comparison with the previous host-controlled **GPU**
implementation, not a CPU baseline. Different measurement sessions can vary.

A complete PCS opening still needs the native schedule, root/recursive payloads,
responses, range/relation Sumchecks and terminal verifier. The raw ring-image
measurement does not price those missing stages. In particular, the earlier
1–3 hour whole-model estimate was withdrawn; see DESIGN.md for the batching
observation that invalidated it.


## Resident projection chain and digit-range leaf, 2026-11-30

The new `measurements/resident-rewrite.csv` includes these reductions. Inputs
are synthetic and timing definitions are unchanged from the preceding section.
One warmup is followed by five range-leaf samples or three projection samples.
Both complete their queued calculations with one submission and no per-round
host readback. The final scalar is read for timing; full proof serialization and
PCS verification are absent.

| New component | Record ms | Execute ms | GPU ms | Dispatches | Submissions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Basis-8 digit-range leaf, 1,048,576 digits | 1.774 | 13.579 | 12.372 | 85 | 1 |
| Reverse projection, 256 rows, width 1,024 to 3,072 | 0.114 | 2.425 | 2.135 | 40 | 1 |

The range timing includes generation of the virtual w(w+1) image, drawing its
20-coordinate anchor, normalized quartic Sumcheck and terminal polynomial
consistency check. It excludes the later Stage-2 binding to committed digits,
product substages for bases 16–64, physical norm constraints and PCS opening.
The transcript test matches coefficient messages and field challenges to the
approved native Akita test interface for degrees 1, 2 and 4, including Boolean
anchors. This is not an end-to-end native PCS proof.

The projection timing starts after the weights, integer forward execution and
output-claim preparation have completed. It includes the remainder evaluation,
bias adjustment, row/column contractions, inner-product Sumcheck and construction
of successor claim points. The remainder authentication/range checks and the
producer's input proof are excluded. A correctness test connects two such
reductions, not an entire MLP or Transformer proof. Projection computes
2^fraction*(claimed_output - bias) + remainder before reducing the raw dot product.

The same run measured the existing quadratic component at 5.476 ms execution,
4.759 ms GPU, 40 dispatches and one submission. Cached inner ring-image/digit
work measured 23.095 ms execution and 22.516 ms GPU. The unchanged MLP-256 and
Attention-256 kernels measured 48.878 ms and 37.145 ms execution; these variations
from earlier samples are not credited as effects of the new proof reductions.
The retained before-relations CSV preserves the earlier numbers. These component
results still do not establish a full-model proof time.

## Root commitment and fused Stage 2, 2026-11-30

[Baseline samples](measurements/resident-pcs-before-fold-fusion.csv). The commitment samples reuse
prepared keys and include transcript absorption. The two setup rows each report
one sample and include source upload and transcript initialization. Other rows
report medians of three samples after a warmup.

| Component | Record ms | Execute ms | GPU ms | Dispatches | Submissions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Root setup, 2 columns of 8,192 entries | 0.84 | 36.98 | 33.45 | 6 | 1 |
| Root commitment, same group | 0.15 | 8.40 | 8.07 | 14 | 1 |
| Root setup, 47 columns of 65,536 entries | 2.13 | 40.75 | 39.92 | 6 | 1 |
| Root commitment, same group | 1.59 | 72.24 | 71.52 | 14 | 1 |
| Fused Stage 2, 1,048,576 digits | 3.83 | 9.36 | 8.25 | 107 | 1 |

Stage 2 uses synthetic relation weights supplied as inputs. Time for constructing
those weights, the preceding stages, successor commitments, and terminal
verification is outside this measurement.

The [later samples](measurements/resident-pcs.csv) use the same Stage 2 inputs
with folding inside the following coefficient kernel. At 1,048,576 digits,
execution moved from 9.36 to 9.10 ms, GPU time from 8.25 to 8.07 ms, and
dispatches from 107 to 67. Both runs used one submission. The measured time
difference is small despite the reduction in dispatches. The implementation
also reuses two buffers for folded values and round partials.

The later run measured 3.46 ms and 2.27 ms for the two compression quotients
of the 2-column and 47-column profiles, respectively. Each sample starts
with resident digits and an existing commitment, then includes the cyclic
key transforms and quotient computation. Digit decomposition and the
successor commitment are outside these samples.

## Fresh model segment implementation

The earlier sections and CSVs refer to previous source revisions. The current
implementation times one equality-factored Sumcheck over 16,384 token positions
and 16 products, with synthetic constant signed i32 operands. Timing starts
before input uploads and ends after reading the final segment records. Device
and shader setup are excluded. On the local Mac, the median of five runs after
one warmup was 4.35 ms (4.25, 4.31, 4.35, 4.77, and 6.90 ms). It dispatches 31
kernels in one command buffer. This input is distinct from previous timings.
No complete model or PCS timing is available for this implementation.

The independent segment verifier took 36.9 microseconds on the same synthetic
fixture. This includes proof decoding, transcript replay, and the terminal
field identity with an already-known constant operand check. It excludes
model verification and PCS authentication. In that run the segment prover
took 4.42 ms.

The greedy output head took 4.72 ms for four requested positions, width 256,
and vocabulary size 32,768. This is the median of five runs after a warmup and
includes weight upload, both GPU passes, and token readback. Each group of 32
vocabulary entries leaves one 20-byte candidate. The temporary candidate
buffer in this fixture is 80 KiB. The run measures fixed-point computation
and selection, with no proof generation.

The new Akita root implementation used 218.29 ms for one 47-column key setup
sample and a 69.10 ms median for a root commitment with those keys cached.
The five commitment samples after warmup were 69.07, 69.07, 69.10, 69.31 and
69.36 ms. The input has 47 columns of 65,536 logical K16 entries. Commitment
time includes address upload, both Ajtai tiers, both compression maps, and
the 256-byte payload readback in one submission. Setup includes CPU generation
of the public coefficient prefix and GPU transforms. Opening and full-model
proof generation are outside this measurement.

The root opening preparation added the D/H key transforms to initial setup
(224.19 ms for this run). With cached keys and resident addresses, the
47-column fixture measured 71.90 ms for root commitment, 8.18 ms for partial
evaluation and H commitment, and 1.70 ms for GPU sparse response and packing
quotient. These are separate medians of five measurements. The fold takes
supplied challenges. Native transcript sampling, other relation quotients,
successor commitments and recursive verification are outside the timings.

## Native root transcript and sparse fold

On the same Mac and 47-column synthetic input, the root commitment took
70.68 ms with cached keys. Opening preparation through H took 8.28 ms.
After H, native transcript replay on the prover side, including both work
nonces, sparse challenge decoding, and construction of the root response
and packing quotient took 3.46 ms. These are medians of five runs after
one warmup. Public setup took 228.57 ms in a separate sample. The fold
sample uses a fixture descriptor and commitment digest and excludes the
other relation quotients, successor commitments, and recursive verification.
The earlier 1.70 ms fold sample started with externally supplied sparse
challenges.

## Root relation quotients

The 47-column fixture, with the actual canonical commitment digest, took
70.90 ms for the commitment and 8.48 ms to prepare H. The fold took
29.97 ms, now including the inner, outer, opening, and compression
quotients in addition to the previous transcript, response, and packing
quotient. Each value is a median of five runs after a warmup. Setup took
247.34 ms in one sample, including both cyclic and negacyclic transforms.
The instance descriptor is still a fixture. Successor witness assembly,
successor commitment, recursive verification, and model proof generation
are outside this measurement.

## First recursive commitment and ring-switch challenges

The 47-column fixture measured 69.86 ms for the root commitment, 8.26 ms
for opening preparation through H, and 101.74 ms for the root fold through
successor commitment and ring-switch challenge generation. The last
measurement includes assembly and commitment of 2,983,680 live witness
digits, and completes in one Metal submission for the accepted nonce. Each
value is the median of five runs after a warmup. Setup including the
successor matrix transforms took 266.13 ms in one sample. These measurements
exclude the Stage 1 and 2 sumchecks, recursive suffix, and model proof.

## Root fold through Stage 1

Apple M3 Pro, 2026-11-30. Synthetic addresses and fixture descriptors.
Wall-time medians of five runs after a warmup. Setup is a separate single
sample. Total measures the full timed interval for each trial, so it can
differ from the sum of individual medians.

| Columns | Setup ms | Root commit ms | H ms | Fold through Stage 1 ms | Total ms | Prefix bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 153.71 | 7.74 | 2.62 | 32.74 | 43.04 | 1,836 |
| 47 | 264.96 | 69.27 | 8.24 | 113.07 | 190.58 | 1,966 |

The fold time includes successor commitment, Stage 1, and the two batching
challenges that precede Stage 2. The previous 47-column sample stopped before
Stage 1 at 101.74 ms. The difference between medians is 11.33 ms and includes
run-to-run variation. The result retains 1,491,296 bytes of Metal buffers
for 2 columns and 5,929,440 bytes for 47 columns, excluding keys, root
inputs and temporary buffers. The two Stage 1 work buffers total 12 MiB
and 48 MiB, respectively. Neither figure is peak process memory.

The same run measured 3.87 ms for the output head and 4.55 ms for the
separate model Sumcheck fixture. Its independent verifier took 40.4 µs.
Full-model timings, complete Akita opening timings, and complete proof
sizes are unavailable.

## Root fold through Stage 2

Same synthetic inputs, Mac, and median procedure as the Stage 1 benchmark.

| Columns | Setup ms | Root commit ms | H ms | Fold through Stage 2 ms | Total ms | Prefix bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 122.74 | 8.22 | 2.61 | 39.67 | 50.23 | 2,832 |
| 47 | 252.64 | 69.44 | 8.26 | 131.14 | 208.88 | 3,060 |

The 47-column fold through Stage 1 took 113.07 ms in the previous run.
The 18.07 ms difference includes Stage 2 and run-to-run variation.
Both sumchecks share the existing 48 MiB field scratch buffers at 47
columns. Stage 2 also allocates about 21 MiB for the three factored lane
weight tables and their folding scratch, plus less than 1 MiB for setup
ring evaluations and smaller tables. These figures are allocation sizes,
not process peak memory. The setup also retains the seeded coefficient
buffer so it can evaluate keys without a host readback or re-expansion.
The timings stop after the root Stage 2 witness evaluation. They exclude
the recursive suffix and a complete model proof or verification.

## First recursive opening and outgoing commitment

Same synthetic inputs, Mac, and median procedure as the Stage 2 benchmark.

| Columns | Setup ms | Root commit ms | Root H ms | Fold through recursive ring switch ms | Total ms | Prefix bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 194.27 | 7.67 | 2.66 | 86.29 | 96.69 | 3,349 |
| 47 | 299.30 | 69.75 | 8.30 | 217.99 | 296.02 | 3,577 |

The fold includes the root and one recursive Metal submission for accepted
nonces. The difference from the earlier 47-column total of 208.88 ms is
87.14 ms, including the additional recursive work and run-to-run variation.
The 47-column result retains 11,267,200 bytes of Metal buffers, excluding
keys, root inputs, and temporary buffers. The outgoing witness is packed as
signed bytes. The first recursive level's sumchecks, the later proof
levels, and model proof generation and verification are outside the timing.

## First recursive Stage 2

Same synthetic inputs, Mac, and median procedure as the previous run.

| Columns | Root commit ms | Root H ms | Fold through first recursive Stage 2 ms | Total ms | Prefix bytes |
|---:|---:|---:|---:|---:|---:|
| 2 | 8.37 | 2.65 | 161.52 | 172.55 | 7,997 |
| 47 | 70.02 | 8.34 | 250.54 | 329.22 | 6,119 |

The previous totals were 96.69 ms and 296.02 ms, respectively. The 2-column
schedule uses a basis-64 range proof with two additional product substages.
The 47-column schedule uses one quartic leaf. These are whole-prefix
differences between runs, not isolated timings for individual substages.
The basis-64 product substages share 64 MiB of field scratch. Their first
three rounds read the packed digits and a lookup table directly before
materializing the folded values. Complete model proof timings remain
unavailable.

## Second recursive Stage 2

Same synthetic inputs, Mac, and median procedure as the previous run.
This run uses the canonical instance descriptor for each catalog row and
setup seed.

| Columns | Setup ms | Root commit ms | Root H ms | Fold through second recursive Stage 2 ms | Total ms | Prefix bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 209.18 | 7.74 | 2.62 | 197.59 | 207.90 | 12,740 |
| 47 | 328.73 | 72.66 | 8.40 | 304.89 | 384.64 | 8,952 |

The total excludes setup. The second recursive level uses reduced evaluation
and skips construction of the relation quotients. Replay tests independently
rebuild the descriptor, check the initial joint claim, and check the value
carried to the next level against the packed witness. The linear factor
at the Stage 2 terminal point still uses a value produced by the GPU in
these tests. The measurements end before the later folds and terminal checks.

## Transition to raw recursive commitments

Same synthetic inputs, Mac, and median procedure. The column profiles
end at different levels because the 47-column schedule requires the
physical L2 norm proof at the third recursive level.

| Columns | Last recursive Stage 2 | Setup ms | Root commit ms | Root H ms | Fold ms | Total ms | Prefix bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 203.52 | 7.71 | 2.65 | 248.59 | 258.94 | 24,915 |
| 47 | 2 | 313.35 | 70.53 | 8.29 | 294.66 | 372.91 | 8,952 |

The total excludes setup. The 2-column prefix now includes two more
commitments, range proofs and relation sumchecks. Its total increased by
51.04 ms between runs. For the 47-column input the two runs cover the
same operations. These measurements use synthetic commitments and exclude
full model proof generation and terminal verification.

## Selective challenge filter and basis-32 digit range

The existing synthetic proof prefixes took 261.56 ms for 2 columns
through recursive Stage 2 of level 4 and 381.32 ms for 47 columns
through recursive Stage 2 of level 2, excluding setup. These medians
cover the same proof scope as the preceding run. The new primitive
tests check Akita's D64 selective challenge pools for 4, 9, and 16
blocks and the two substages of the basis-32 range proof. The timings
do not include a fold with the physical L2 norm proof enabled.

## Fourth recursive Stage 2 in both profiles

Same synthetic inputs, Mac, and median procedure. The 47-column proof
now includes the scheduled selective L2 challenges, integer norm cap,
the fused range and norm sumcheck, and the Stage 2 virtualization term
in its third and fourth recursive levels.

| Columns | Setup ms | Root commit ms | Root H ms | Fold ms | Total ms | Prefix bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 207.28 | 7.70 | 2.62 | 249.38 | 259.71 | 24,914 |
| 47 | 325.31 | 69.90 | 8.23 | 356.58 | 434.99 | 21,258 |

The total excludes setup. The 47-column prefix took 53.68 ms longer
than the preceding run, which ended two recursive levels earlier.
The comparison includes run-to-run variation. The 2-column proof omits
the compression-binary challenge in the raw level. These timings end
before the fifth recursive level, the terminal opening and model proving.

## All recursive levels and terminal response

Same synthetic inputs, Mac, and median procedure. The fold timing now
includes all five recursive levels, terminal response and host
Golomb-Rice serialization.

| Columns | Setup ms | Root commit ms | Root H ms | Fold and terminal ms | Total ms | Proof bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 217.70 | 7.83 | 2.61 | 293.93 | 304.11 | 76,970 |
| 47 | 320.39 | 72.28 | 8.08 | 402.45 | 483.06 | 73,364 |

The total excludes setup. The test independently checks the terminal
signed response bounds, recovers the omitted last opening and inner
matrix images, and checks their digests and the carried opening claim.
Earlier Stage 2 replay tests use GPU-generated relation weights, so
this test is not a standalone verifier benchmark. Full model proof
generation and verification are outside these measurements.

## Independent Stage 2 checks in the proof replay

The test now reconstructs the expected Stage 2 evaluation on the CPU for
the root and all five recursive levels. It uses the public key, transcript
challenges and opening metadata. It closes the proof at the terminal
response and requires EOF. The harness still compares other intermediate
values with prover diagnostics.

On the same synthetic inputs, the prover took 297.16 ms for 2 columns
and 474.75 ms for 47 columns, excluding setup. Proof sizes were 76,970
and 73,364 bytes. The same five-sample median procedure was used. These
timings cover the same operations as the preceding run. The test harness
does not provide a standalone verifier timing.

## Standalone CPU opening verification

Same synthetic inputs and five-sample median procedure. Verification uses only
the public statement and the complete proof generated by Metal.

| Columns | Prover setup ms | Commit and prove ms | CPU verifier setup ms | Verify ms | Proof bytes |
|---:|---:|---:|---:|---:|---:|
| 2 | 222.85 | 298.51 | 139.50 | 114.61 | 76,970 |
| 47 | 332.96 | 490.79 | 199.81 | 244.51 | 73,364 |

Setup is measured once per profile and excluded from the per-proof times.
Verification uses a prepared public matrix on one CPU thread. These
measurements cover the PCS with synthetic inputs.

## Full Qwen3-0.6B forward trace on Metal

Checkpoint revision `c1899de289a04d12100db370d81485cdf75e47ca`. These
measurements use prefixes of the saved 1,024-token sequence, with greedy
selection at the last position over all 151,936 vocabulary entries.
Each median uses three samples after a warmup. Weight loading and BF16
conversion took 662.90 ms and are excluded from the forward timings.

| Tokens | Forward and greedy selection | GPU layer-boundary buffers |
|---:|---:|---:|
| 8 | 25.70 ms | 0.91 MiB |
| 32 | 70.90 ms | 3.63 MiB |
| 128 | 284.53 ms | 14.50 MiB |
| 512 | 1.617 s | 58.00 MiB |
| 1,024 | 4.623 s | 116.00 MiB |

Across the benchmark process, macOS reported a 1.16 GiB maximum RSS
and a 1.42 GiB peak memory footprint, including the weights and scratch
allocations. No model proof is generated in this measurement.

An independent NumPy implementation of the Q14 equations produced the
same layer-boundary digest and both selected token IDs for a separate
32-token fixture. The test also checks that the same first eight tokens
produce identical layer outputs when traced alone.

## Qwen3 QKV projection reduction

One measured sample on the real checkpoint, layer 0, 8 tokens, and
non-Boolean field evaluation points. The GPU replays the pre-attention
RMS and QKV projections, then proves their batched linear relation
in one Metal command buffer. CPU verification includes reading the
three public weight tensors. Model load and forward trace are separate.

| GPU wall time | CPU verifier wall time | Reduction bytes |
|---:|---:|---:|
| 4.27 ms | 49.24 ms | 336 |

The test independently evaluates the normalized input and rejects a changed
remainder claim and a truncated reduction. This measurement covers the
linear reduction. Exact rounding constraints and authentication of the
rounded-output and remainder claims are pending.

## Akita opening of Qwen3 projection remainder digits

One measured sample on the same eight-token layer-0 fixture. Metal
replays the projections and holds their signed remainders on device.
The K16 packing and commitment run in one command buffer. The opening
uses the native 16-variable, 47-column schedule and the CPU verifier
checks the resulting proof. Setup, model load, and trace are excluded.

| Replay and commit | Open | CPU verify | Proof bytes |
|---:|---:|---:|---:|
| 51.96 ms | 363.77 ms | 233.28 ms | 73,325 |

The regression independently recomputes one row per Q, K and V tile
and checks its four digit evaluations and the unused columns. This
measures authentication of the digit polynomials. It does not measure
the proof of correct rounding or a complete model proof.

The 16-variable profile fits 11 tiles per group. A layer with 1,024
tokens would require 94 groups for QKV remainders alone with this layout.
The catalog also includes larger domains, such as 25 variables and
34 columns. Those profiles are outside the current implementation.

## Batched reduction to Qwen3 remainder openings

One sample from Qwen3-0.6B layer 0, with 13 active tokens padded to
a 16-token evaluation domain. One 16-round Sumcheck batches the Q, K,
and V remainder evaluations across two Akita commitments. Both groups
are opened at the same derived point.

| Replay and two commitments | Sumcheck and two openings | CPU verify | Proof bytes |
|---:|---:|---:|---:|
| 89.50 ms | 736.21 ms | 469.22 ms | 148,685 |

Proof bytes include 512 bytes of Sumcheck messages and the 47 field
evaluations disclosed by each opening. They exclude the two public
commitment payloads. Setup, model load, forward trace, and the separate
QKV matrix-product reduction are excluded. The latter took 4.61 ms to
prove and 48.32 ms to verify. The timings cover the remainder evaluation
binding, before per-entry rounding constraints and the whole model proof.

## Output head and final normalization reductions

One sample from Qwen3-0.6B with eight input tokens and one requested
output row. The output-head reduction includes the winner dot product
and an evaluation of the raw logits across all 151,936 vocabulary
entries. The CPU reads the public weight tensor from the checkpoint.
The final normalization reduction consumes the normalized claim from
the head and returns a claim for the last layer's residual at that row.

| Relation | Metal wall time | CPU verification | Reduction bytes |
|---|---:|---:|---:|
| Output head | 15.55 ms | 1.599 s | 336 |
| Final RMSNorm | 6.40 ms | 71.25 µs | 336 |

The test checks both terminal evaluations explicitly and independently
recomputes the winner dot product, the full-vocabulary limit differences
and the normalization sum of squares. The timings exclude model loading,
trace, the witness proofs of greedy selection and rounding, and PCS.

## Chained residual projection reductions

One sample from Qwen3-0.6B with eight tokens at one output position.
Each layer replays the causal prefix and batches its MLP down projection
and attention output projection in a single Sumcheck. The test passes
the residual evaluation from the final RMSNorm through all 28 layers
and checks the last claim against the public embedding. The verifier
also rejects an altered residual claim or a different input token.

| Portion | Metal wall time | CPU verification | Reduction bytes |
|---|---:|---:|---:|
| 28 layer reductions | 260.96 ms | 1.516 s | 13,440 |

Bytes include the 416-byte Sumcheck record and four 16-byte claims per
layer. Model loading, trace, final RMSNorm, output head, and embedding
verification are separate. The measurement excludes the producer proofs
for MLP and attention and the PCS authentication of rounding remainders.

## Gated MLP reductions

One sample from Qwen3-0.6B with eight input tokens at one output
position. The CPU verifier passes the MLP claims from the residual
reductions to the corresponding MLP reductions for all 28 layers.
Each MLP reduction replays its causal prefix, proves the gated product
relation, and reduces both input projections onto the same normalized
activation claim. The GPU carries the product challenge into both
projections within one command buffer.

| Portion | Metal wall time | CPU verification | Reduction bytes |
|---|---:|---:|---:|
| 28 MLP reductions | 402.08 ms | 1.852 s | 28,224 |

Proof size includes the 16-byte product remainder claim per layer.
The time excludes the initial trace and separate residual reductions.
SiLU lookup, normalization and rounding witness proofs are outside
these measurements.

## Attention value and score reductions

One sample from Qwen3-0.6B with eight input tokens at one output position.
At each layer, a single Metal command buffer carries the causal weighted
value relation into the QK score relation. It retains the key/head point
on the GPU. The CPU verifier checks both cubic Sumchecks. The reference
test independently evaluates the terminal Q, K and V claims and the
scores, exponential weights and denominators for one layer.

| Portion | Metal wall time | CPU verification | Reduction bytes |
|---|---:|---:|---:|
| 28 attention reductions | 134.20 ms | 2.07 ms | 34,496 |

The size includes the sixteen denominator claims and one rounding
claim per layer in addition to the Sumcheck records. These measurements
exclude proofs of correct Softmax, RoPE, normalization, and rounding.

## Rotary reductions

One sample from Qwen3-0.6B with eight input tokens at one output position.
Each layer replays the Q/K projections and per-head normalization once.
The two rotary reductions are recorded in the same Metal command buffer.
The independent CPU verifier derives the terminal weight from the public
sine and cosine values. The test also checks the pre-rotation Q/K
evaluations directly for one layer and rejects an altered remainder.

| Portion | Metal wall time | CPU verification | Reduction bytes |
|---|---:|---:|---:|
| 28 layers, Q and K | 134.14 ms | 3.23 ms | 23,296 |

The size includes both remainder claims per layer. Timings exclude
the initial trace, separate attention reductions, and the witness
proofs for rounding and per-head normalization.

## Softmax denominator and QKV digit row-sum constraints

One sample on the corresponding real-model fixtures above. The
attention Sumcheck independently batches the per-head sum of
exponential weights with the weighted value relation. The remainder
Sumcheck independently batches the total indicator mass for active
rows, padded rows, and unused columns with the three numeric claims.
Both changes keep the previous number of Sumcheck rounds and Akita
openings.

| Portion | Metal wall time | CPU verification | Proof bytes |
|---|---:|---:|---:|
| Attention reductions, 28 layers, 8 tokens | 149.24 ms | 2.14 ms | 34,496 |
| QKV remainder reduction and two openings, one layer, 13 tokens | 747.51 ms | 462.15 ms | 148,637 |

The real-model remainder replay and the two root commitments took
93.26 ms separately. Changes in the Akita proof's encoded bytes depend
on the transcript. These measurements include the new row-sum and
denominator constraints. Exact rounding, Boolean indicators and
exponential table lookups remain outside their scope.

## Boolean QKV digit coefficients

One sample from Qwen3-0.6B layer 0, 13 active tokens and two commitments.
The remainder Sumcheck batches the numerical claims, row sums, and
coefficient booleanness. The first four rounds consume packed addresses.
The remaining rounds use at most one folded field value per digit row.
The verifier checks the three relations through the same two Akita
openings as in the preceding measurements.

| Replay and commitments | Sumcheck and two openings | CPU verify | Proof bytes |
|---:|---:|---:|---:|
| 92.21 ms | 756.05 ms | 461.69 ms | 148,946 |

The model Sumcheck record grows from 512 to 768 bytes. The final
proof size also includes the transcript-dependent Akita proof bytes.
These measurements do not include the narrower remainder range
or the signed tie-breaking conditions of the round-to-nearest rule.

## QKV remainder bounds

One sample from Qwen3-0.6B layer 0, 13 active tokens and two commitments.
Each encoded remainder uses fourteen radix bits and a unit increment.
The independent verifier checks the allowed addresses of the highest
digit through the same cubic Sumcheck and Akita openings. A Metal test
checks packing at each of the 16,385 integer remainders in the range.

| Replay and commitments | Sumcheck and two openings | CPU verify | Proof bytes |
|---:|---:|---:|---:|
| 89.61 ms | 737.82 ms | 463.12 ms | 148,896 |

The Sumcheck record remains 768 bytes. This measurement includes the
closed remainder interval. It excludes the sign condition that specifies
which endpoint is valid for a signed half tie.

## MLP RMSNorm and residual fanout

One sample from Qwen3-0.6B with eight tokens and one requested output
row. The layer verifier consumes the output in reverse dependency
order: down projection, gated MLP, RMSNorm with the skip evaluation,
then the attention output projection. The final claim in each layer
feeds the preceding layer. The test follows this chain over all
28 layers to a public embedding and rejects a changed skip claim.

| Portion | Metal wall time | CPU verification | Reduction bytes |
|---|---:|---:|---:|
| MLP normalization and fanout, 28 layers | 100.38 ms | 2.31 ms | 10,304 |
| Both residual projections, 28 layers | 254.02 ms | 1.545 s | 23,296 |

Bytes include the scalar claims that are not already supplied by
the consumer. Each reduction currently replays the prefix it needs.
The timings exclude the other model relations, PCS and rounding
witness proofs. The two output projections use separate Sumchecks:
the point for the attention output is generated by the preceding
normalization Sumcheck.

## Shared layer replay

The reverse model reductions now reuse one causal replay per layer.
On the eight-token chained fixture, the 28 replays took 73.95 ms and
the replays plus the residual, MLP, normalization, attention and rotary
reductions took 917.28 ms in one sample. The proof layouts are unchanged.

The table uses the same saved token prefixes as the forward benchmark,
with one warmup and three timed samples per length. Each replay uses
the existing layer-boundary activations and releases its scratch
before replaying the next layer.

| Tokens | Full forward trace | Replay, all 28 layers |
|---:|---:|---:|
| 8 | 25.93 ms | 33.28 ms |
| 32 | 72.48 ms | 82.56 ms |
| 128 | 290.82 ms | 315.82 ms |
| 512 | 1.653 s | 1.686 s |
| 1,024 | 4.597 s | 4.728 s |

The table measures compute and buffer preparation, excluding the reverse
Sumchecks, witness constraints, PCS openings and verification.

## Selected-row replay

Same Qwen3 checkpoint, token prefixes, and three-sample median procedure
as the shared replay above. The reverse reductions request one query
row. Replay computes K and V across its full causal prefix. It computes
Q, scores, attention and MLP intermediates only for the requested row.
The post-MLP residual is taken from the existing forward checkpoint.

| Tokens | Full forward trace | Full-prefix replay, 28 layers | Selected-row replay, 28 layers |
|---:|---:|---:|---:|
| 8 | 25.94 ms | 33.28 ms | 25.30 ms |
| 32 | 72.55 ms | 82.56 ms | 33.91 ms |
| 128 | 299.13 ms | 315.82 ms | 69.10 ms |
| 512 | 1.626 s | 1.686 s | 206.55 ms |
| 1,024 | 4.547 s | 4.728 s | 374.71 ms |

At 1,024 tokens the score buffer for one replay shrinks from
32.03 MiB to 64 KiB. This is buffer capacity. The benchmark
excludes reverse Sumchecks, witness proofs, PCS and verification.
The regression test compares the selected query, scores, attention
output, intermediate residual and gated MLP against the full replay,
and verifies the connected reductions on the eight-token fixture.

## Per-head RMSNorm for Q and K

One sample from the eight-token Qwen3-0.6B fixture with one output
position. Each of the 28 layer proofs consumes the two claims from
RoPE and returns evaluations of the projections before normalization.
K covers the causal prefix. The two proofs share a Metal submission
and reuse the selected-row replay. The GPU inverts denominators in
groups of up to 128. The CPU verifier batches their inverses as well.

| Portion | Metal wall time | CPU verification | Proof bytes |
|---|---:|---:|---:|
| Q and K head norms, 28 layers | 144.67 ms | 3.40 ms | 51,968 |

Proof bytes include the squared-norm values as 64-bit integers and
the rounding evaluation claims. The test also covers seven active
tokens in a padded domain and rejects altered squared norms. The
measurement excludes the replay, exact rounding proofs, the QKV
projection proof, and PCS.

## QKV projection with distinct token points

One sample from Qwen3-0.6B with eight tokens and one requested
output position. The protocol batches Q at the selected row, K
at the point derived from RoPE and head normalization, and V at
the point from the weighted attention relation. The reduction
reuses device buffers from the selected-row replay.

| Portion | Metal wall time | CPU verification | Reduction bytes |
|---|---:|---:|---:|
| QKV projections, 28 layers | 136.75 ms | 1.334 s | 13,440 |

The test derives all three input claims from their consumer
proofs and checks the combined input evaluation directly for
one layer. Proof size includes the three remainder claims per
layer. A separate 13-token test verifies the remainder claims
at distinct points with two Akita openings, in 748.78 ms to
prove and 484.91 ms to verify, with 148,886 bytes. That test
measures only one layer. These results exclude the proof of
exact rounding and the remaining causal-prefix layer relations.

On the eight-token checkpoint fixture, all 28 attention input normalization
reductions together took 76.70 ms on Metal and 2.96 ms for CPU verification.
The layer-zero input claim was checked against the public tokens. This timer
excludes the other layer operations and PCS authentication of remainders.

With QKV and attention input RMSNorm encoded in one Metal command buffer per
layer, their combined wall time was 198.92 ms across the same 28 layers and
eight tokens. QKV writes its challenge coordinates directly into the next
transcript. The prover issues one completion wait per pair. The CPU verifier
runs after collecting the pair and is excluded from this timing. This is a
partial-proof benchmark.

For a 1,024-token Qwen3-0.6B input with the final query selected, the 28
attention reductions took 2.961 s in total, issuing one Metal command buffer
per layer for the value and score relations, RoPE, Q/K RMSNorm, joint QKV
projection and input RMSNorm. The forward trace took 4.802 s, layer replay
409 ms, and independent CPU verification of these reductions 1.727 s.
The fixture supplies a separate output and residual claim per layer. Their
construction and the final public embedding check are outside these timers.
The measurement covers one query per layer and excludes lookup, rounding,
greedy selection and Akita authentication. It is not an end-to-end proof time.

For the same 1,024-token trace, recording the selected query's residual,
MLP, normalization and attention reductions together took 3.193 s across 28
layers. Trace generation took 4.654 s, replay 0.409 s and verification
5.218 s. The fixture supplies each layer's output claim independently.
These timings exclude the full sequence proof and its PCS openings.

## Qwen3-0.6B, 1,024 tokens, final position selected

The prover follows the greedy output claim through all 28 blocks to the public
input embeddings. Each row records one run on the M3 Pro. The second column
includes the forward trace, head commitments and model Sumchecks. The PCS
column covers all 13 head groups to the stage named in each row. Rows from “All six folds” onward include the terminal opening.
The last column times the CPU verifier separately.

| Model relations included | Trace and model (s) | Head PCS (s) | Combined prover (s) | CPU verification (s) |
|---|---:|---:|---:|---:|
| Arithmetic chain to embeddings | 9.573 | 2.100 | 11.673 | 5.074 |
| With SiLU table reductions in every block | 9.887 | 2.071 | 11.959 | 5.837 |
| With SiLU address reductions in every block | 10.205 | 2.050 | 12.256 | 3.709 |
| Including the first recursive Akita relation per group | 10.323 | 2.317 | 12.640 | 6.849 |
| Through the second recursive digit range per group | 9.963 | 2.522 | 12.485 | 5.998 |
| Through the second recursive evaluation relation per group | 10.098 | 2.716 | 12.814 | 6.660 |
| Through the third fold and its raw commitment per group | 10.154 | 2.947 | 13.101 | 13.010 |
| Through the third recursive evaluation relation per group | 10.261 | 3.151 | 13.412 | 7.564 |
| All six folds and terminal opening per group | 10.441 | 4.328 | 14.769 | 9.003 |
| With public embedding RMSNorm division checks | 10.262 | 4.236 | 14.497 | 8.145 |
| With bound row sums for mixed-row RMSNorm checks in all layers | 10.289 | 4.264 | 14.553 | 7.843 |
| With the selected Softmax keys and row masses bound in all layers | 10.379 | 4.330 | 14.709 | 9.418 |

The third fold carries 222,976 signed digits for the 13-variable profile
and 288,768 for the 16-variable profile. Each successor commitment contains
128 field elements (2,048 bytes). The final row times CPU verification of the model
reductions and all 13 complete head openings. One-time public key setup is outside the timers.

At 1,024 tokens, the RMS row sums occupy 5,816,320 bytes. The 27 inner
attention blocks add 7,077,888 bytes of row masses, selected key indices, and
signed dot products. These quantities are disclosed in the proof. All selected
outputs share them. The last two measurements used 13 head PCS groups and one run per version.

The four SiLU address evaluations in each inner block are outstanding claims.
The timings exclude authentication of the remaining block lookup, rounding
and range witnesses.

## Serialized Qwen reduction and greedy Akita openings

Qwen3-0.6B, 1,024 input tokens, greedy output at position 1,023, one sample.
Trace and model reduction took 10.152 s. Producing the 13 complete output-head
openings took 4.219 s, for 14.371 s combined before serialization. Reading
the bytes, reducing the model to the embedding and checking all 13 openings
took 8.278 s with the public verifier key already prepared.

The file occupied 14,429,914 bytes. Of these, 953,206 bytes held Akita
openings and 12,894,208 bytes held disclosed RMSNorm and attention row
statistics. The test also rejected a missing byte and an appended byte.
These numbers exclude the outstanding inner-layer lookup and rounding proofs.

## Common SiLU digit point

For each of the 27 inner blocks, four quadratic rounds reduce the differently
queried SiLU nibbles to four column evaluations at one address point. Metal
counts the digits at the row challenge and absorbs both the round messages
and the terminal values on device. The CPU derives the point independently.
In the checkpoint test at position zero, four columns from a reconstructed
gate fit one K16 group and the independent verifier checks one complete Akita
opening. That group's root is supplied by the test. Production model files
still omit the inner address commitments and their openings.

Qwen3-0.6B, 1,024 input tokens and greedy selection at the final position.
One run took 10.570 s for trace and reverse reduction and 4.282 s for the
13 output-head openings, 14.852 s combined. The file occupied 14,435,118
bytes. Each selected position adds 5,184 model bytes for the new rounds and
terminal evaluations across all inner blocks.

## Inner SiLU openings in the model file

Qwen3-0.6B, the first 16 tokens of the 1,024-token input and greedy selection
at position 15. The forward pass bound two K16 roots per inner layer. The CPU
verifier consumed all 54 SiLU openings from the file and interpolated the
opened channel evaluations over the 16 input positions. This exercises the
47-column boundary, which splits one token's four digits across groups.

| Measured portion | Wall time |
|---|---:|
| Trace, model Sumchecks and commitments | 2.240 s |
| 12 greedy openings | 3.926 s |
| 54 SiLU openings, including reconstructing their commitments | 17.391 s |
| CPU model reduction and verification of all 66 openings from bytes | 60.435 s |

The three generation intervals total 23.556 s before serialization. File
size was 5,533,212 bytes. The inner one-hot constraints, lookup interval
bounds, and other model rounding witnesses remain outstanding. For one output
at position 1,023 this layout needs 2,376 SiLU openings. At the measured
16-token rate these openings alone would take about 12.8 minutes to generate.
The earlier 1,024-token measurements excluded them.

## Inner SiLU one-hot verification

Same 16-token checkpoint and output position 15. Each of the 54 SiLU groups
also proves Booleanity, one selected address per live channel, zero padding
and the two-bit upper digit. The group Sumcheck ends at the point used for
its single Akita opening. The other 12 openings cover the greedy head.

| Measured portion | Wall time |
|---|---:|
| Trace, model Sumchecks and commitments | 2.297 s |
| 12 greedy openings | 3.871 s |
| 54 SiLU groups including commitments, Sumchecks and openings | 17.070 s |
| Combined generation before serialization | 23.237 s |
| Independent CPU verification of the model reduction and all openings | 25.864 s |

One run. The file was 5,615,464 bytes. Each SiLU group adds 47 query
evaluations and 48 Sumcheck coefficients (1,520 bytes). Akita proof lengths
also vary. The benchmark does not isolate the GPU time of the new Sumcheck.
The SiLU interval inequalities, inner softmax lookup and rounding constraints
remain outside this verified statement.

## Bounded SiLU intervals in all inner layers

Qwen3-0.6B, 16 input tokens, one greedy output at position 15. The proof file
now ties the four interval distances in each of the 27 inner layers to
nonnegative integers before checking the selected SiLU table entry. The
address columns used 54 Akita openings. The bounded distances added 73.
Reserving seven hexadecimal digits for each of four distances in every layer
would have required 270 additional openings. The trace instead selected the
digit positions used by each layer across the entire prefix, then bound this
selection and its commitments before the model challenges.

| Measured portion | Wall time |
|---|---:|
| Trace, model Sumchecks and commitments | 3.234 s |
| 12 greedy openings | 3.956 s |
| 127 SiLU groups, including reconstruction, Sumcheck and opening | 41.193 s |
| Generation before serialization | 48.383 s |
| Independent CPU verification from the file | 91.968 s |

The file contained 11,152,154 bytes. The previous 23.237 s run did not
prove the four inner interval inequalities. The forward and reverse phases
keep the gate tensors and challenges on Metal. Between the phases the host
reads one 64-bit mask for each of 27 layers to schedule the used groups.

### Qwen3-0.6B with authenticated inner Softmax lookup intervals

For 16 tokens and one selected output, the file now includes both the
exponential table addresses and the two nonnegative distances that place
each causal score gap in its table interval. The 27 inner layers add 54
Akita openings to the 127 SiLU openings. The 12 greedy openings are unchanged.

| Measured portion | Wall time |
|---|---:|
| Trace, model Sumchecks and commitments | 3.838 s |
| Greedy openings | 4.105 s |
| All 181 lookup openings | 57.637 s |
| Generation before serialization | 65.580 s |
| Independent CPU reduction and opening verification from the file | 72.967 s |

The serialized file occupied 15,281,654 bytes. The preceding 48.383 s
generation and 11,152,154-byte file covered SiLU but omitted these exponential
constraints. Both measurements still exclude proofs for outstanding rounding
conditions. These runs do not measure complete inference proofs.

A second run selected zero-based positions 14 and 15 from the same 16-token
sequence. Both prefixes occupy the same 4,096-row attention tile. File
verification passed for both outputs against the shared commitments. Trace and
reverse reductions took 5.113 s, greedy openings 7.484 s and the 360 lookup
openings 111.652 s. The file occupied 30,088,368 bytes and verification took
221.089 s. Other host workloads ran concurrently, so these times do not
establish how throughput scales with the number of requested outputs.

### Two-stage QK rounding in every block

Qwen3-0.6B, 16 tokens, one selected output. Both QK divisions now have
authenticated quotient and remainder bounds over the causal keys. The inner
27 layers pack the digits with the score-gap bounds. The final layer packs
them with the greedy output witnesses. No intermediate Q or K commitment is
needed.

| Measured portion | Wall time |
|---|---:|
| Trace, model Sumchecks and commitments | 4.052 s |
| 12 greedy openings | 3.969 s |
| 208 lookup openings | 69.466 s |
| Generation before serialization | 77.486 s |
| Independent file verification | 88.145 s |

The file occupied 17,329,397 bytes. The preceding measurement with the same
input took 65.580 s to generate a 15,281,654-byte file and omitted the
general QK rounding bounds. This change added one Akita group per inner
layer at this length. These timings still measure a partial inference proof.

A four-token run selected positions 2 and 3 in the same tile. The partial
reduction returned output IDs 429 and 1459. Trace, reverse and commitments took
3.901 s, the 23 greedy openings took 7.590 s, and the 276 lookup openings
took 82.863 s (94.354 s before serialization). Independent verification took
155.202 s for the 23,459,279-byte file. Selecting two positions changes the
number of openings, so these times do not measure scaling with input length.

### Final post-attention RMSNorm

The 16-token checkpoint run selected token 504 and took 72.714 s before
serialization (4.032 s for trace, reverse and commits, 3.856 s for 12 greedy
openings, and 64.826 s for 208 lookup openings). Independent verification of
the 17,329,870-byte file took 75.790 s. The final MLP's normalization digits
fit into the existing greedy groups for this input. The proof grew by 473
bytes over the previous 16-token file. Timings are single runs of the partial
reduction and include variation in opening generation.

### Inner post-attention RMSNorm

For 16 tokens and one requested position, all 27 inner post-attention
normalizations added four 47-column groups per layer. The 316 lookup openings
took 106.578 s and the 12 greedy openings took 4.235 s. Trace, model reduction
and commitments took 5.958 s, for 116.772 s total before serialization and a
25,522,104-byte file. The preceding final-layer-only run took 72.714 s and
produced 17,329,870 bytes. These partial-proof timings are single observations
on a shared machine. The additional 108 openings follow from the layout.
Independent file verification succeeded in 335.077 s wall time. Other
CPU-intensive jobs were present during verification, so this run cannot
isolate how much of that wall time the extra openings added.

### Attention input RMSNorm

The same 16-token fixture selected token 504. Trace, reverse reductions and
commitments took 7.800 s (7.707 s on Metal). The 12 greedy openings took
4.297 s and the 424 lookup openings took 151.205 s. Total prover time before
serialization was 163.302 s and the file occupied 33,713,082 bytes. The 27
additional attention input normalizations contributed four openings each.
Layer zero used the public embeddings. The MLP residual fanout used the
existing Sumcheck throughout. Other CPU-intensive jobs ran on the same Mac.
Independent CPU verification of the serialized partial proof took 361.386 s.

### Device handoff from lookup to Akita

On the same 16-token statement and proof format, encoding the lookup Sumcheck
and the start of its Akita opening in one submission removed 424 host waits.
The 424 lookup openings took 152.462 s, compared with 151.205 s with a host
wait between the two operations. Both files were 33,713,082 bytes. This
change removes CPU synchronization without a measured speedup on this input.

### Final-layer query RMSNorm

For 16 tokens and one selected position, 75,776 additional base-16 witness
digits fit in the same 12 greedy groups. They authenticate nearest rounding
for all 16 query heads at the selected position. Lookup groups stayed at 424.
Trace, reverse reductions and commitments took 7.809 s, greedy openings
4.166 s and lookup openings 146.273 s. The partial proof took 158.247 s
before serialization and occupied 33,713,852 bytes, 770 bytes more than the
previous format on this fixture. Group counts can change for larger batches.
The eight-token fixture also matched the separate NumPy calculation of
all 564 greedy polynomial evaluations, including the new query-head digits.
Independent verification succeeded in 725.909 s wall time. Other jobs
were using the CPU during verification. This run does not isolate the
verification cost of the added query checks.

### Final-layer query projection and RoPE

The 16-token fixture still selected token 504. Adding nearest-rounding
checks for the Q projection and RoPE added 102,400 base-16 digits per
selected position. On this fixture the greedy groups increased from 12 to
13 and the lookup groups stayed at 424. Trace, reverse reductions and
commitments took 7.853 s, greedy openings 4.327 s and lookup openings
142.617 s. Total generation before serialization was 154.798 s. The
serialized partial proof occupied 33,789,053 bytes, up 75,201 bytes.
The eight-token fixture matched 611 independently calculated polynomial
evaluations. The 32-token fixture also checked the model reductions for
three selected positions in nonmonotonic order.
Independent verification of the 33,789,053-byte file took 276.312 s.

### Residual projection rounding in the inner 27 layers

On the same 16-token fixture, authenticating the Attention output and MLP down
projection in each inner layer added 216 Akita openings, from 424 to 640 lookup
openings. The residual fanout Sumcheck and its evaluation point are unchanged.
There were 13 greedy openings. Trace, reverse reductions and commitments took
11.434 s, greedy openings 4.481 s and lookup openings 222.718 s. Total generation
before serialization took 238.634 s and the partial proof occupied 50,172,112
bytes. The additional checks cost 83.836 s of prover time and 16,383,059 bytes
on this input compared with the preceding run. These are single runs.
Independent CPU verification of the serialized file took 931.718 s wall time
while other jobs were active. Truncating the file or appending a byte was rejected.

### Inner K and V projection rounding

At 16 tokens with one selected position, the prover returned token 504. The
54 additional K and V projection checks brought the lookup openings from 640
to 856. Trace, reverse reductions and commitments took 15.073 s, 13 greedy
openings took 4.466 s and lookup openings took 302.141 s. Total generation
before serialization took 321.680 s. The serialized partial proof occupied
66,556,424 bytes. Compared with the preceding run, 79.423 s of the 83.046 s
increase was in lookup openings.

For the CPU verifier, collecting repeated terms by matrix column and ring
gave identical recursive relation evaluations on two input sets for each
of the two supported ring degrees. The 64-coefficient evaluation took
194.6–200.4 ms before and 11.7–11.8 ms after. The 128-coefficient evaluation
took 56.1–63.8 ms before and 5.8–7.4 ms after. These are isolated evaluations
with the same inputs to both implementations. The 16-token prover timings
above exclude verification. The independent verifier accepted that serialized
proof in 1,096.603 s using the verifier build measured in that run.

The trace-relation evaluator was compared against its scalar formula for
six layouts, each with and without the physical witness term. All twelve
field results and span lists matched. The old evaluator took 13.3–116.7 ms
and the new one took 1.1–6.3 ms across these cases. The independent
schoolbook-ring and Akita opening regression passed for both schedules after
both verifier changes.

### All 28 Qwen3 blocks with head RMSNorm, attention division and final K/V rounding

On the real Qwen3-0.6B checkpoint, input IDs `46358 44378 35762` at
output position 2 produced greedy ID 429. The independent verifier accepted
the 68,650,081-byte proof, including every model identity, 13 output-head
openings and 876 lookup openings. An independent replay of the saved bytes
also passed. These timings were recorded while other tests were active.

| Three input tokens, one output | Wall time |
| --- | ---: |
| Forward execution, reverse model Sumchecks and commitments together | 26.350 s |
| Output-head Akita openings | 6.379 s |
| Lookup Akita openings | 517.587 s |
| Total before serialization | 550.316 s |
| Verification in the original run | 182.327 s |
| Verification of the saved file with arithmetic checked before PCS | 132.623 s |

The prover spent 94% of the measured generation time on lookup openings.
The two verification runs used different system loads. Their timing
difference does not isolate the effect of reordering the checks. The table
excludes checkpoint loading and public key setup.

For one selected position at the end of 1,024 input tokens, that
layout required between **313,899 and 368,061 lookup openings**. This is a
count from the layout, independent of Metal timing. Only the observed SiLU
and attention masks change it within that interval. Each inner layer has
23 narrow and two wide rounding inputs, plus four lookup layouts for SiLU
and the attention scores and intervals. The final layer makes four queries
per query head. The rounding archive alone is 5.75 GiB at that length.
Writing an opening as it finishes removes the need to retain the entire
serialized proof on the prover. It leaves the opening count unchanged.

### Full Qwen3-0.6B model and Akita openings after batching the final V projection

The 16-token benchmark uses the same Q14 checkpoint, input IDs and last
greedy position for both backends. Both return ID 504. Generation includes
writing the proof and excludes model loading, key setup and verification.

The model verifier now authenticates eight KV-head evaluations together for
the final V projection. All sixteen query heads share the within-head channel
point and retain their own time weights. At 16 tokens this removes 60 openings.
At 1,024 tokens it saves 3,600 openings for the final position, leaving
310,299 to 364,461 depending on the model's lookup masks.

For the 16-token file, 2,978 distinct lookup roots contain 127,263 live
columns. The inner blocks alone commit 2,754 groups of rounding witnesses.
Deduplicating identical commitments would save zero groups on this input.
With 3,158 lookup openings, a total budget of 13.32 seconds leaves less
than 4.22 ms for each opening even before accounting for the model.

Using the 16-variable, 47-column PCS, the median complete opening of a
single committed group went from 321 ms to 256 ms. Each median uses six
warm observations from two runs. The encoded proofs matched byte for byte
(73,314 bytes). The timer includes the recursive opening and serialization
and excludes the model lookup Sumcheck. The GPU now accumulates signed
small digits in bounded integer limbs before reducing in the field.
The RMSNorm Sumcheck also finishes its last eight rounds within one Metal
threadgroup, following the structure of FlashProve's token Sumcheck.

| Single last-token selection, 16 input tokens | GPU Akita |
| --- | ---: |
| Forward and witness capture, device time | 0.039 s |
| Lookup commitments, device time | 14.809 s |
| Reverse model and output head, including its commitments, device time | 1.484 s |
| Model and commitments, wall time | 16.349 s |
| Thirteen output-head openings | 3.358 s |
| 3,158 lookup openings | 859.761 s |
| Generation including writing the proof | 879.473 s |
| Independent CPU verification | 415.458 s |
| Proof size | 244,720,729 bytes |

The previous 16-token measurement took 51.185 s for the model and
commitments, 4.275 s for output-head openings and 1,087.449 s for 3,218
lookup openings. Its proof occupied 249,232,824 bytes. In the new run
lookup openings account for 97.8% of generation time. The existing
CPU-oriented BitZ prover generated and wrote its 33,991,455-byte proof
in 13.320 s and verified it in 1.628 s on 11 threads.
The independent verifier also rejected truncation, a trailing byte and a
modified winning score. An unrelated compiler workload was active during
CPU verification.

For a CPU-only comparison, a benchmark-only binary returned false from
both optional Metal hooks in BitZ to select its existing CPU fallbacks.
There were seven GKR fallback calls and zero projection calls. It generated
the same-size proof in 24.119 s and verified it in 2.362 s.
