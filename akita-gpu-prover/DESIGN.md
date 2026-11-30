# GPU Akita prover

Rust implementation is confined to `src/lib.rs`; MSL is in `src/prover.metal`.
Tests are separate. Neither model-specific proving crate is a dependency, and
no implementation source from either crate is copied or included. Akita supplies public schedule/layout metadata, seeded matrix derivation,
range topology, challenge representation and native Sumcheck/grinding channels.
It supplies no CPU private-witness computation. Jolt supplies
field arithmetic, the Metal runtime, transcript and Sumcheck protocol primitives.

## Complete target

Keep the Jolt K=16 catalog and `(8, 2)` chunk geometry from Jolt revision
5022101f9a38cff9c9b26289f0c27b124d0602d0, admitted with Akita revision
5668262bcc0e8ddef005051fa66ad84255431294. Preserve its verifier equations,
Fiat-Shamir order, norm bounds, opening conventions and recursive witness layout.
An application model runs and proves on GPU; layer boundaries remain Sumcheck
chains. Only compact range/lookup witnesses require application commitments.
Akita recursive commitments remain required by the PCS itself.

GPU storage holds packed one-hot addresses, signed digits, field-valued reduced
suffixes, public matrices and live recursive state. CPU records the static
protocol sequence and handles proof I/O. The live transcript, grinding,
challenges, folds and dependent tensor contractions execute on GPU. A GPU result is not an oracle:
each exposed evaluation must close against Akita or the public statement.

The complete PCS backend must implement source openings, recursive response
construction, balanced digit decomposition, inner and outer commitments, Stage 1
range/norm, Stage 2 relation, optional Stage 3 setup accumulation and terminal
encoding. Standalone arithmetic or Sumcheck tests do not constitute a complete
Akita opening proof. No CPU proving fallback is allowed to be labelled GPU.

## Arithmetic and memory

Use the existing Akita field `2^128 - 0xffffa7f7`. Signed digits stay packed until
random folding requires field values. Equality weights remain factored. Delay
one-hot materialization through the first four rounds. Sumcheck reductions retain degree+1 values on GPU; do not read back whole
witness arrays or return round coefficients to a CPU transcript. High-degree relations retain their original degree and use tiled reductions.

Negacyclic commitments use small-prime CRT NTTs. Reconstruct centered integer
convolutions before reducing to the Akita field; check the reconstruction bound.
Use transformed public keys across commitments. Digit decomposition is balanced,
checks its terminal carry, and produces the next source on GPU. Workspaces are
bounded by the current group/level rather than the whole model. Never assume a
recursive witness is smaller than its predecessor.

## Validation

Compare GPU arithmetic with independent exact CPU calculations on edge inputs.
Replay GPU Sumcheck messages with Jolt's CPU verifier and check the terminal
polynomial relation; altered claims must fail. Full completion additionally
requires an unmodified Akita verifier to accept a complete GPU-generated PCS
proof, followed by model-level proof/verify. Timing is separate from correctness;
no speedup is inferred from running a kernel on GPU.

## FlashProve references

Reference revision: `9e2bdd8ff5bf9c62f18263d7dac189b0400b260c`.
Read the corresponding source before extending each computational component.
Its hash-based PCS and field parameters are not substituted for Akita's.
Existing Akita prover backend interfaces do not determine this crate's storage
or execution architecture. The production `ProofProgram` records the native transcript directly on GPU.
The CPU callback driver is retained only as a test reference.
No handle registry, CPU backend or unsafe Send/Sync wrapper is introduced.
Full PCS transcript integration remains unfinished.

| Component here | FlashProve source | Application and boundary |
|---|---|---|
| `Gpu::fused_round`, `round_sum` | [token_sumcheck.cuh](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/token_sumcheck.cuh) (`tsc_pairs`, `k_tsc_resident`) | Compute pending folds and next polynomial from the same loaded values. Metal prefix reduction remains an ordered dispatch in the same submission. Transcript, PoW and challenges stay on GPU; the last rounds share one resident threadgroup. Metal does not offer a CUDA cooperative resident grid. |
| `EqSumcheck` | Same source (`tsc_round`, normalized inner polynomial) | Omit current/past equality factors without division. Akita's omitted-constant representation is preserved; zero equality factors are explicitly tested. |
| Packed digits and deferred folding | [products.cuh](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/products.cuh) | Keep small integers compact until necessary. No Tensor Core implementation or equivalent Metal matrix acceleration is claimed. |

[Component measurements](BENCHMARKS.md) include unsuccessful Gram results and
raw CSVs, so later changes need not rediscover that tradeoff.

## Model path under construction

Matrix projection, plain/gated MLP execution, reverse projection, combined
activation/clamp reductions and radix-16 range reconstruction now run from
resident model tensors. Model-private integers are not uploaded as field arrays.
Sign, absolute-value and clamp helpers are views of the same input allocation.
Canonical padding is performed on GPU, including non-power-of-two feature widths.
Up/gate fanout can be consumed by one mixed projection Sumcheck, with no new
intermediate commitment. Model claims must be transcript-bound before mixing.

The range relation independently mixes reconstruction, one-hot row sums,
Booleanity and a public high-nibble predicate. It supports widths through 96 bits;
no claim of 128-bit integer range semantics is made. Only packed one-hot addresses
are application commitment inputs. Terminal one-hot evaluations still require
PCS authentication. Constructing a valid range witness on GPU alone is not a
range proof.

Both Ajtai commitment stages and native-order digit planes can execute in one
command buffer, retaining only the public result and a checked carry flag on the
host. This still does not implement the recursive opening protocol. Independent
CPU convolution tests check the equations; they do not certify a schedule's SIS
parameters or transcript.

FlashProve `products.cuh` supplies the small-digit/exact-reconstruction approach,
not a copied kernel. Its CUDA integer Tensor Cores are replaced with bounded
exact float32 sums on Metal. FlashProve `engine_gpu.cuh` and `fold.cuh` motivate
resident data and reuse of coefficient forms; Jolt's EqPolynomial computes the
small public factors in the current implementation. FlashProve's
`hiding/lookup_tie.cuh` has also been read: its multiplicity/product-tree argument
requires commitment binding before its challenges. A standalone product tree or
activation-table read is not substituted for that authenticated argument.

## Integrated execution and opening preparation

`Gpu::qwen3` states the model flow directly. Its definition includes input and
post-Attention RMSNorm, Q/K/V projections, Q/K head RMSNorm, fixed-table RoPE,
GQA, causal Attention, output projection, residuals, gated MLP and final RMSNorm.
`Qwen3Recorder::attention` consumes each query tile and `layer` consumes each
completed layer. A recorder can spool them without keeping earlier GPU tensors.
Retaining records is explicitly the recorder's memory responsibility. The
executor is not a completed model prover, a checkpoint loader or a greedy proof.

Further FlashProve sources at the revision above:

| Component here | Reference | Application and boundary |
|---|---|---|
| `Gpu::normalize`, `normalization_moments` | [integer arithmetic](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/vllm/integer_model/integer_model/arithmetic.py) | Exact wide integer statistics and explicit remainders. This implementation retains floor rescaling and integer square-root semantics; it does not substitute FlashProve's nearest rounding. |
| `Gpu::qwen3`, `attention_tile`, head layout | [Attention forward](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/attn/forward.cuh), [kernels](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/attn/forward_kernels.cuh) | Reuse each GQA K/V head and process query chunks. Our calls currently synchronize at kernel/operation boundaries; FlashProve's asynchronous CUDA stream is not reproduced. Our Softmax proves the minimum shift for the sum limit, not FlashProve's max-based division by the row sum. |
| Commitment source FFT scratch | [engine GPU](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/engine/engine_gpu.cuh) | Preserve compact input and avoid an expanded witness encoding. Akita uses CRT ring transforms here, rather than FlashProve's hash-based commitment. |
| Future authenticated table reads | [lookup tie](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/lookup_tie.cuh) | Its keys and multiplicities are bound before the lookup challenges. Current table reads have no such completed argument and must not be accepted as lookup proofs. |

`prepare_opening` implements the scalar-multiplier, base-field Lagrange branch
of Akita's evaluation-trace preparation, with source order
`[block][position][coefficient]`. The per-block E rows, their block contraction
and native `[ring][digit][coefficient]` planes remain resident. It currently
requires a power-of-two source with full blocks; it does not silently stand in
for subring coefficient packing, truncated live blocks or role projection.

`fold_response` consumes Akita `SparseChallenge` values supplied by the protocol
caller, applies their signed negacyclic shifts directly to packed source digits
or one-hot addresses, and checks exact integer coefficient and squared-norm
caps before digit decomposition. It does not draw its own challenges or decide
their distribution, entropy, retry policy or admitted bounds.

`digit_range_stage` gets the product arities and leaf coefficients from Akita's
`DigitRangePlan`. Product nodes share the digit buffer and evaluate only on
access, then materialize their reduced suffix after a random fold. All canonical
bases replay against the existing Akita Sumcheck verifier in tests. Native Stage-1 stream tests replay all product/leaf messages and grinding,
including a nonzero direct physical-L2 case from the catalog. These are protocol
fragments with explicit test grinding plans, not a complete PCS security test.

`relation_product` constructs the exact quotient Q in
`A(X) w(X) = reduced(X) + (X^D + 1) Q(X)` using
`Q = (cyclic - negacyclic) / 2`. Both transformed matrices are public setup
material. The cyclic key is private to `RelationKey`, so a caller cannot use it
as an Ajtai commitment key. Both products and the quotient use a single ordered
command buffer. This supplies a necessary witness component; it does not yet
construct every native compression/role-projection row or prove Stage 2.

## Scheduled GPU integration

`AkitaPlan::standard` admits the exact Jolt catalog and `relation_plan` derives
all nonterminal layouts, quotient plans and outgoing ring dimensions from it.
`commitment_keys` expands only public matrix prefixes for the selected fold.
`commit_witness` keeps A images,
balanced T digits, native unequal B slices, packed negative-binary digits and
compression quotient rows on GPU. The compressed terminal is not a full opening.

`prepare_packed_opening` uses native public axis splitting, then performs the
position, coefficient-packing, block and tail contractions on Metal. Native
opening-ring projection is explicit; full-block evaluation-trace preparation
is not substituted for this mandatory root/first-fold path.

`prove_stage1` follows native product messages, interstage challenges, optional
integer norm prefix, norm-merge challenge, fused norm Sumcheck, virtual values
and final range image. Stage 2 must still bind the exposed physical response to
its Z digit addresses. `response_weights` provides compact public segment/radix
factors for that reduction, while zero-extended responses retain only their live
physical prefix during folding.

`prove_stage2` fuses range-image reconstruction with public linear weights and
negative-binary constraints. `restricted_equality` implements the single MLE of
`eq(tau,i)` restricted to native compression intervals. Multiplying a separately
extended equality polynomial and support indicator would give a different
polynomial and is not used. Dyadic interval descriptors and the public point
replace a full field table; every random-point evaluation remains analytic.
The caller must construct the full transcript-bound relation/opening/setup
weights; accepting arbitrary caller weights is not PCS verification.

`fold_subring_response` and `fold_images` use native subring challenge embedding
before Z and T folding. Challenge generation, commitment binding and scheduled
rejection sampling still belong to the unfinished complete protocol controller.

A complete model proof remains gated on public setup-prefix preparation,
full Stage-2 weights, Stage-3 setup accumulation, recursive transcript/terminal
encoding, unmodified whole-PCS verifier acceptance and authenticated model lookups.
No intermediate model tensor commitment or CPU private-witness fallback has been
added to bypass that work.

Recursive commitments use each fold's exact live input length. A short final
block shares the compact input allocation and contributes virtual zeros; it is
not expanded or uploaded again. Compression runs only for scheduled compressed
payloads. Later raw payloads use the same A/B pipeline without the compression
ladder. Tests cover every recursive fold in the catalog, including both payload
modes and non-power-of-two live inputs.

The B gadget splits each A image into B-ring coefficient chunks before balanced
decomposition. This matches Akita's `opaque/owned_prefix/streaming.rs` B-input
construction and the B-stride checks in `witness_build/relation_quotient.rs`.
It is not the different digit-major ordering at the larger A-ring degree.

## Group witness bodies

`prepare_group` resolves A and opening-ring dimensions, source/response digit
depths, live block counts and the opening method from the consuming fold. It
prepares one E table per polynomial and one full-width Z response per native
chunk, aggregating claims with the supplied native challenges. Empty chunks
retain zero Z responses; their E and T intervals are empty. A short final block
contributes zeros without reading into the following polynomial's source.

`compact_slice` keeps the original allocation and stores an element offset and
live prefix length. Both opening methods now accept such views. Evaluation-trace
preparation also supports short blocks and independent opening-ring projection;
only live E rows are decomposed. These changes do not alter the original
power-of-two/full-block numerical semantics.

`GroupWitness::parts` borrows native E/T source intervals directly and places
claim-major spans within each chunk's semantic segments. `assemble_witness`
accepts these subdivisions only when they completely cover each required
segment, without crossing its boundary or filling an alignment gap. It still
rejects a Z/E/T-only body where quotient/compression tails are required.
The sum of chunk norms is checked with integer overflow rejection against the
provided aggregate cap. These helpers do not sample challenges, bind roots,
prepare setup-prefix groups or authenticate the unfinished full opening.

## Complete numeric recursive witnesses

`group_quotients` preserves the native signs: consistency uses the high part of
challenge times E; A uses `high(challenge*T) - high(A*Z)`; B uses `high(B*T_hat)`.
The scalar-extension field in this crate makes the evaluation-trace Z multiplier
constant in X, with no Z-side consistency high part. Coefficient packing keeps
its own subring dimension. This must not be generalized to extension-field
multipliers without their additional Z high-half contribution.

Cached negative A/B images replace repeated products. In particular, the A row
is `(cyclic(challenge*T) - cyclic(A*Z))/2`, using the already valid negative-image
identity. This is witness generation; the verifier still has to enforce that
identity through the native Stage-2 relation. Independent ordinary-convolution
tests check each row family's quotient and sign.

`assemble_recursive` concatenates E digits in the canonical group order, computes
the shared D image and H compression, decomposes required quotient rows at their
own role dimensions and fills every native witness segment. F bits/quotients
come from the cached B commitment material. The commitment source view uses the
exact live length; the Stage-1/2 view includes zero padding and shares the same
packed allocation. Direct-L2 response reconstruction reads Z digit addresses on
GPU and never creates a padded field table or reads witness arrays on CPU.

The admitted catalog includes `ReducedEvaluation` as well as `QuotientLift`.
Product keys therefore select only the transforms required by the native mode.
Reduced folds generate neither quotient rows nor compression high halves; their
negative-binary conversion and ring product use one submission per map. Requiring
quotient rows at every level would both contradict the catalog and waste work.

FlashProve's `engine_gpu.cuh` and `fold.cuh` at the reference revision were read
again for this step. They retain row representations and derive further forms
from those resident tables. The application here is representation reuse and
bounded GPU intermediates; FlashProve does not supply Akita's ring identities,
quotient signs, SIS parameters or this crate's recursive transcript.

Numeric witnesses, range-check reductions and a committed successor are still
not a complete PCS proof. Native challenge/grinding order, full Stage-2 weights,
optional Stage-3 setup accumulation and the terminal verifier remain required.

## Full-field relation products

Reduced-evaluation relation weights require native-ring products with full field
coefficients. The six-prime CRT path is exact for a field coefficient times a
signed byte, not for a direct product of two 128-bit coefficients. Feeding full
field values into that path would invalidate its integer reconstruction bound.
`field_ring_product` therefore decomposes one operand into 17 balanced byte
planes, uses the existing public ring transform for every plane, and recombines
the exact reduced products in the Akita field. A metadata view changes digit
batch order without a source transpose or 17 copies of the public setup.
Decomposition, products and recombination share one submission; the CPU reads
only a four-byte overflow flag. This is ring arithmetic for relation weights,
not a new commitment to model intermediate tensors. Stage-2 weight compilation
and the complete transcript controller remain unfinished.

## Native quotient-lift linear weights

`quotient_packing_weights` follows canonical native E/Z/T and quotient addresses
for the A/B/D relations, uses the native coefficient-packing events and adds the
native F/H compression table. It is restricted to the base-field quotient-lift
packing path. Public setup contractions at alpha run on CPU; no private witness
is downloaded for them. Setup and constraint event categories remain distinct.

Power-event columns store one coefficient-power vector and one vector of lane
scalars. GPU folds retain this factorization through the common coefficient
coordinates, then materialize the smaller lane domain. Sparse addends retain
sorted indices and values through those same coordinates. They do not allocate
a padded field table at entry. Stage 2 accepts several public linear addends;
its degree, round count and native messages remain unchanged.

Native coefficient-packing power events contain E and quotient contributions,
but are not the whole packing equation. Z consistency and the direct scalar
opening are additional non-power terms. Omitting them failed the root equation.
`packing_linear_weights` derives both from native prepared tables and gadgets.
An integration test uses production fold challenges, a GPU-generated complete
recursive witness, compressed public F/H payloads and the unmodified native
RHS/packing claim helpers. Their complete quotient-lift linear identity now
matches. This is a check of the root linear identity, not a complete Akita proof.
Separate native Stage-2 replay tests check combined linear addends and compression
Booleanity, including sparse cancellation and index-zero support.

Remaining work includes reduced-evaluation weights, authenticated setup-prefix
openings/Stage 3, transcript-wide binding/grinding and terminal verification.
The model-level authenticated lookup and final proof entry point remain open.
No whole-opening or whole-model performance improvement is inferred here.

## GPU transcript and dependent execution

The implementation follows `token_sumcheck.cuh` at the pinned FlashProve
revision: fuse pending folding with the next polynomial and retain a small
suffix in a resident kernel. Akita's 128-bit field and Keccak/PoW protocol stay
unchanged. The tail holds at most 1,536 field entries (24 KiB), with at most
512 entries per column. Larger prefixes use ordered dispatches in the same
command buffer. No round coefficient, challenge or witness travels through a
CPU controller. Metal's smaller shared-memory budget and this field differ from
FlashProve, so its throughput is not inferred from this execution pattern.

Native message compression omits the linear coefficient in ordinary rounds and
the constant in normalized rounds. Normalized equality handles tau=0 and tau=1
without division. Fixed-tape vector draws consume the entire native candidate
pool, even when enough canonical candidates appear early. PoW searches
consecutive 128-nonce batches and selects the least accepted nonce, including
the u64 boundary. Failure aborts without fallback or weakened difficulty. Least-nonce selection
is a byte-reproducibility choice, not an extra verifier constraint.

A program can absorb public fields, send fields, derive GPU points, contract a
tensor at those points and consume the result in later Sumchecks. Shared prefix
arenas are reused only in command order; returned points, claims and terminal
values have separate allocations. `flush` executes an input-streaming portion
and retains the GPU sponge for the next portion. Its proof chunks concatenate
exactly as a single submission. Scratch scales with the largest queued
Sumcheck, while inputs and exported reductions remain caller-owned.

The old CPU transcript controllers were removed from production rather than
selected by a switch. `tests/support/reference.rs` contains the previous
controller only for correctness and same-work component comparisons.
`codex/akita-before-device-transcript` preserves the pre-rewrite commit.
Complete recursive PCS statement binding, GPU challenge-dependent public
relation compilation, authenticated model lookups and the final model verifier
remain unfinished. A complete Akita opening is not claimed.

## Code cleanup

The measured-slower Gram path and its shader were removed. Scalar value-major
digit decomposition/recomposition and standalone digit norms were also removed;
Akita uses the ring-major `digit_planes` implementation. Tests reconstruct its
values independently, including terminal-carry rejection. Historical component
measurements remain in BENCHMARKS.md.

CPU-stepped Sumcheck control and diagnostic evaluation live only in the private
unit-test reference module. Production relations no longer allocate a duplicate
term buffer or own a host challenge vector. Tests retain the old controller for
exact native-protocol comparisons. No CPU proving switch is exposed.

Command recording owns pipeline lookup and dispatch counting once. Kernel order,
grids, shared scratch and synchronization boundaries stay unchanged. Allocation,
failure-flag checking and nonce serialization share their implementations.

## Native difficulty changes the optimization target

The 9-bit scalar Sumcheck benchmark is stress-only; native degree pricing in
this field generally gives 2–3 bits for our supported Sumcheck relations. The
latest component comparisons, full native plan histogram, external-source
investigation and measurement caveats are recorded in BENCHMARKS.md. Preserve
those distinctions when proposing changes. Do not carry the stress-only PoW
percentage into model estimates.

The implemented endpoint combines compressed-coefficient arithmetic, SIMD
reduction, transcript preparation, difficulty-sized PoW search, reuse of the
winning sponge state and challenge extraction. Prefix rounds use two ordered
dispatches and no CPU return. The 32-bit-interleaved Keccak candidate did not
beat the smaller 64-bit implementation and remains test-only. Native transcript
bytes and verifier equations are unchanged. See the paired before/after results
and selection rationale in BENCHMARKS.md. A mining kernel's bulk hashes/second
is not a prediction of low-difficulty challenge latency.
