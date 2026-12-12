# Masked digit lookup and grouped openings

[Implementation](src/bin/flashprove-ga.rs) · [Lookup](src/bin/flashprove-ga/lookup.rs) ·
[Reduced G and A results](results/flashprove-matrices.log) ·
[Shared qa and full-shape CUDA results](results/flashprove-lookup.log)

## Scope and decision

Use the native grouped opening as B's reference for the next integration test.
The six underlying commitments and the final evaluation point are identical
in both arms. Only the PCS bytes are compared. The 846 lookup scalars,
32 final sumcheck coefficients, six evaluations and the commitments are
outside the byte columns. The grouped run checks one proof per reader.

| Reader | Matrices | READs | U3 length | Separate bytes | Grouped bytes | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| First G | 9 | 184 | 23552 | 393420 | 106454 | 72.94% |
| A | 5 | 80 | 10240 | 393096 | 106475 | 72.91% |

These are reduced synthetic data with the published matrix names and read
multiplicities. Each matrix has 128 columns and 16 to 64 cell rows. U3 has
synthetic equality points and a local part order. The two readers share qa.
Each also commits its local packed matrices in one vector, U3, ZZ, BZ and
a fresh mask row. All six are padded to 16 variables. G and A use distinct
domains within the test transcript. Shared input binding is the only
connection between these reader proofs. No sequential model state is proved.

The experiment covers the smallness layer for the listed matrices. The
model's separate function and range lookups, nonlinear operations, norms,
attention and routing identities, weight and residual links, and the
FlashProve byte transcript still have to be connected. In particular the
synthetic b and bA cells carry no valid model multiplicity claim. Neither
model accuracy nor full segment runtime follows from this fixture.

## Reduction

Follow the [lookup machinery](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L790)
and [digit tables](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L1173).
After commitment to ZZ and BZ, draw shift and alpha. Key leaves are
alpha − shift × call − digit. A table leaf is
1 + bit × (alpha − 1 − shift × call − table value). The high table repeats
every 256 rows, while the low table has 1024 distinct rows. Compare the
key root to the product of the 32 plane roots raised to powers of two.
Use 31 cubic ties, 16 key levels and 11 table levels. Reduce the terminal
table product and the identity bit² − bit separately. The count and the
two plane evaluations are bound to BZ. The terminal key point reads ZZ.
The smaller qa-only case has 15 key levels.

For equality rounds of a degree-k polynomial with coefficients g_d,
update the running value by adding sum over d from 1 to k of
g_d × (r^d − z). This eliminates the constant term. The committed random
mask entries supply the nonconstant coefficients of each hiding polynomial
and one constant per sumcheck. For an end value v the prover sends
v + beta × mask. Substituting the value plus Y times the mask in the
summand gives a degree-two or degree-three final round. Each residual is
linear in mask entries, public messages and the final committed arrays.
The verifier regenerates these residuals without the witness. It combines
them with powers of a fresh eta before the existing TIE, READ, count and
padding reduction. Local SHA3 framing and the low-bit-first order differ
from the reference. This code is not a FlashProve proof decoder.

For each reader the tester changes one digit beyond the high table,
moves one multiplicity to a different row with the total fixed, and adds
two to bit zero while subtracting one from bit one. The last transformation
preserves the reconstructed multiplicity. All three recomputed lookup
residuals are nonzero. These are witness-level tests. Separate verifier tests
reject six message substitutions and all 32 altered final round coefficients.
The grouped verifier also rejects a pair of changed evaluations whose
contributions cancel in the terminal scalar.

### Security limits

The reduction discloses evaluations of the mask and source polynomials
and unmasked final sumcheck messages. The intermediate masks do not
establish a hiding PCS. Publishing a witness replay file discloses its
contents. Only use the exporter for synthetic inputs. The transcript and
checks are for experiments, including assertions and fixed-size assumptions.

Conditionally on independent uniform challenges, a false fixed residual
vector among the 62 lookup contributions survives eta batching with
probability at most 62/|E|. The final 16 quadratic rounds add at most
32/|E|. The lookup roots, intermediate protocols, ternary tests, padding,
PCS, challenge sampling and Fiat–Shamir require their own analysis.
For the published worked examples the [G count table](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L126)
gives 803 claims for the first group and 801 later. The
[A formula](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L188)
gives 767 for one shift. The corresponding chi degree bounds are
32,005,922, 32,005,792 and 14,166,782 using NCm + Q − 1. This is
an estimate for the original batching applied to Ext2. It is separate
from the fixture's eta, chi and tail challenges.

## C experiments

[Both synthetic full-size cases](results/flashprove-index.log) use the
[host oracle](../flashprove_akita_qa.cpp) after the first three column
rounds. C-Index keeps 192 products indexed by polynomial b and block h.
The direct scalar matches. C-Reduce pads b to four with a public zero.
Two quadratic rounds over b leave 64 products. Their coefficient vector
matches direct interpolation at both challenges. The mixed source must
use exactly that interpolation, including its zero fourth component.

This clarifies the cost of C-Reduce. Its two rounds process 128 + 64
pairs including padding. The six remaining rounds of B process 189.
A zero-aware first round can specialize 64 pairs. Fewer rounds alone
do not predict lower work. In both cases changing two terminal partials
can preserve the scalar. A modified root still has to authenticate the
projections. The change cannot assume that Akita's internal folding
challenges equal the external index point. No modified root or SIS
argument was validated. Keep B as the working baseline.

## GPU checks

The [CUDA replay](research/ga.cu) uses the adapted FlashProve tail.
It reconstructs the signed packed lanes, forms ZZ independently,
checks the two product roots and recomputes TIE, round coefficients and
terminal evaluations. The Mac supplies public challenges, witness tables
and the remaining coefficient vectors. The GPU does not run the masked
lookup transcript or Akita PCS.

The [full-shape kernels](research/ga-full.cuh) use separate synthetic data.
The row projection scans column-major live packed rows. A separable fixture
allows an independent check of every column. Each median uses nine CUDA
event intervals after warmup. The product run builds both padded key
calls with periodic digits. Its oracle uses multiplicities and explicit
padding factors. Only the product levels are timed once. These measurements
exclude initialization, lookup sumchecks, transfers and PCS.

| A40 kernel | Shape | Milliseconds |
|---|---|---:|
| qa projection | 21846 × 1536 | 0.5277 |
| af projection | 21846 × 5990 | 2.0219 |
| as projection | 21846 × 7200 | 2.4382 |
| G key product | 134217728 leaves | 11.3732 |
| A key product | 67108864 leaves | 5.7404 |

## Reproduction

Follow the [original setup](flashprove-ga.md) with a private scratch
directory for each run. Include ga-full.cuh in the CUDA build directory.

```sh
mkdir -p /tmp/ga-many
cargo +1.99.1 run --release --bin flashprove-ga -- --matrices --group /tmp/ga-many
cp research/ga.cu research/ga-full.cuh /tmp/ga-many/
cp /path/to/akita-cuda/fp64.cuh /tmp/ga-many/
(cd /tmp/ga-many && python3 /path/to/research/ga-kernels.py /path/to/FlashProve)
# On the A40 with the scratch files
nvcc -DGA_MATRICES -std=c++17 -O3 -arch=sm_86 ga.cu -o ga && ./ga
```

For the qa-only masked replay and full-shape kernels replace --matrices
with --lookup and -DGA_MATRICES with -DGA_LOOKUP. The earlier no-flag
fixture reproduces the original binary inputs. Mask randomness changes
transcripts and can vary serialized proof lengths.
