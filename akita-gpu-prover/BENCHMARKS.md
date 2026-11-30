# Metal component measurements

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
