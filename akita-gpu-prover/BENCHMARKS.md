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

The optional three-variable Gram path is substantially slower for large field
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
  --test measure -- --ignored --nocapture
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
