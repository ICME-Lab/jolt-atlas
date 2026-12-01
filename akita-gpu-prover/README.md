# Akita GPU prover design and measurements

## Current implementation

The dependency-free crate produces and verifies a degree-two Sumcheck for
the group evaluation reduction in the segment design. It binds the group
commitment and evaluation requests before the proof rounds. The Metal
prover uses the same transcript as the Rust verifier and keeps the
evaluation columns and intermediate folds on the device through the
whole reduction. Public equality factors use separate suffix tables for
two halves of the domain. The host reads the completed round records and
terminal values after one submission.

The verifier hands one common point and its terminal values to the Akita
authentication boundary. The tests use an independent scalar polynomial
evaluator there. The Metal input is currently supplied by a host upload.
The committed K16 group binds its root to the reduction transcript and
uses the same resident selectors for both operations. Up to four leading
rounds evaluate the sparse selectors directly, then materialize only the
folded table. The projection fixture uses five embedding rows and the
first Q-projection matrix from the local Qwen3-tiny checkpoint. Its four
rounding-key digits per projection output match independent dense
Sumcheck records and scalar opening-point evaluations. The terminal
point drives packed partial evaluation of the same resident selectors.
Position weights and the low coefficient weights produce one partial
ring per column and block. Recombining the remaining inner and block
coordinates on Metal reproduces the terminal scalar for each column.
The same submission commits the balanced digits of those partial rings
with the D matrix and compresses the resulting image to the 256-byte H
payload. The two-prime matrix executor and compression maps are shared
with the source commitment. The opening path supports one group and
one, two, four or eight witness chunks at a shared base-field point.
The D input follows chunk, claim and block order. The partials, D image and
compression witnesses stay on the device. A scalar reference checked
the H payload for packed and full-ring partials from the projection
fixture. The standalone base-field root binds the commitment digest,
point, scalar claims and H. It draws the evaluation batch, applies
the fold-response nonce and scheduled work, and squeezes the group
message. The sparse decoder feeds Metal in claim and block order.
The kernels compute chunk-local signed Z responses,
enforces the requested coefficient bound, decomposes Z into balanced
digits and forms the packed consistency and A quotients. B and D
quotients are produced alongside their commitments from cyclic and
negacyclic products using both cached matrix transforms. The Z digits
and all four ordinary quotient spans stay on Metal. Successor assembly
writes the chunk-major Z/E/T bodies, ordinary quotient digits and both
interleaved F/H layers into a signed-byte device buffer. It zero-fills
the specified chunk alignment, relation padding and final Boolean
domain padding. The compressed successor commits that same resident
buffer using the exact live length. Signed input digits feed the same
two-prime matrix executor used by B and D. Its inner A pass uses the
negacyclic transform; B retains both products for its quotient. The public descriptor and commitment profile header still come
from the caller. Stage 1 binds the compressed successor, draws the ring-switch points,
and runs the range-product and leaf sumchecks over the resident signed
witness. Each substage runs in one Metal submission including its
Keccak round challenges and proof of work. The first two rounds use
class tables when the basis is 16. An independent CPU replay checked
the basis-16 proof, the child claims, and the range-image evaluation
on the Qwen3-tiny projection fixture and rejected a changed field.
Stage 2 and the recursive verifier remain to be connected.
Metal setup expands the Akita SHAKE256-paged public coefficient stream
directly into one shared allocation, with pages generated in parallel.
The K16 root consumes resident one-hot selectors. One submission computes
the sparse inner A image, packs balanced digits in the sliced B layout,
uses two-prime negacyclic transforms and exact CRT to obtain the B image,
and runs both negative-binary compression maps. Only the 256-byte root
is downloaded. The A and B images and compression witnesses remain
on-device. The same public coefficient prefix serves A, B and both
compression maps. The caller supplies the commitment geometry, which is
checked for arithmetic bounds and still needs to be tied to a trusted
opening schedule. Model integration and recursive opening are pending.

```sh
cargo test --offline --manifest-path akita-gpu-prover/Cargo.toml
```

For a synthetic 16-variable, 47-column group with 94 evaluation requests,
the median was 13.968 ms over five warm release-mode reductions. The
timer includes public factor preparation and record readback. It excludes
witness upload, setup, verification, and the Akita commitment and opening.
The completed records were checked against independent affine evaluations.

For a synthetic 512-coefficient B image with resident input and setup,
the two compression maps and root readback took a median of 0.443 ms
across five warm release-mode invocations. The seeded root matched an
independent Python SHAKE256 and integer polynomial-product vector.
The vector also checks the public stream across squeeze-block and
page boundaries. This time covers the compression ladder only.

A synthetic 47-column fixture with 65,536 K16 selectors per column
took a median of 33.325 ms over five warm complete root commitments.
The timer starts with resident selectors and the prepared B transform
and includes the A and B images, both compression maps and the root
readback. Setup and B-key transformation together took 25.627 ms in
that run. The fixture used D128 A, D64 B, four B slices and 33 radix-16
digits. Its geometry is supplied explicitly. Two smaller mixed-ring
fixtures verify the full path against an independent scalar negacyclic
implementation with unequal B slices, zero padding and missing selectors.

With the 47-column K16 fixture, the complete root followed by the
20-round reduction for 47 requests took a median of 61.618 ms over five
warm runs. The reduction interval alone was 29.064 ms. These figures
include round and root readback and exclude witness upload, setup,
recursive opening, model constraints and verifier time. With the prepared D matrix and the same fixture, partials at retained
dimension 64, scalar recomposition, D commitment and H compression and
readback took a median of 11.196 ms over five warm invocations. This
interval includes host weight preparation. Recursive proof generation
and verification are outside this measurement.

On the same 47-column fixture with eight response chunks and
16 supplied monomials per challenge, Z digit generation and packed
consistency quotient construction took a median of 23.690 ms for
five warm invocations, including challenge upload and bound-status
readback. A scalar check on the projection fixture matched the full
response and quotient coefficients for one chunk and eight chunks,
including empty ranges, and exercised bound rejection. After adding A, B and D quotients, the
same benchmark measured separate five-run warm medians of 45.762 ms
for the source root with B quotients, 19.702 ms from partials through
D/H with D quotients, and 25.019 ms for Z and the packing/A quotients.
The benchmark uses supplied challenges and an explicitly selected
synthetic geometry.

For the same 47-column fixture, assembly of the eight-chunk witness
took a median of 1.736 ms across five warm invocations. The input Z/E/T
and all quotient and compression material were resident. The native
test compared the entire output against a CPU layout and polynomial
calculation from the Qwen3-tiny projection fixture, for one and eight
chunks including empty chunks and all alignment padding.

The unfiltered sparse decoder uses the protocol's word-padded bit
stream, magnitude split, and colexicographic ranks. Independent vectors
exercise mixed magnitudes, zero rank bits, and slots wider than 128
bits. The standalone Keccak duplex matches the pinned Akita
transcript known answer. Independent vectors cover the evaluation work,
response nonce, fold work and the continued squeeze. The 47-column
synthetic arithmetic path through its successor root took a warmed
median of 173.335 ms with the root transcript in the loop. This
fixture uses explicit work parameters and synthetic descriptor bytes.

On the same 47-column fixture, the eight-chunk successor had
19,664,512 live one-byte coefficients. The successor commitment took
55.310 ms, and the measured interval from the original root through
that commitment took 174.195 ms (five-run warmed medians with prepared
keys and supplied sparse challenges). This interval covers the
implemented arithmetic path and its reduction replay. It excludes
the native recursive proof and model constraints. The Qwen3-tiny test
also compares the successor payload with an independent scalar
commitment and rejects insufficient source-digit depth.

The 47-column, eight-chunk fixture measured a warm median of
154.292 ms for root Stage 1. The corresponding interval from root
commitment through successor commitment was 176.040 ms. They are
separate five-run medians. Stage 2 and recursion are outside both
intervals. The basis-16 product substage allocates 768 MiB in its two
field scratch buffers for the fixture's 2^25-entry Boolean domain.

## Archived implementation

Commit `c633ea03e` preserves the dependency-free K16 Metal prototype.
Its synchronous API uploaded selectors and returned every intermediate
ring coefficient to the host. The prototype and its build and test files
have been retired from the working tree.

A local release-mode synthetic replay on Metal used 256 key terms and
five warm invocations. The D128 case processed 192,512 selectors and
returned 94 output rings in a median 2.568 ms. The D512 case processed
196,608 selectors and returned 24 rings in a median 5.324 ms. The timers
included the host-facing call and excluded key creation. They covered
one inner ring product batch per group. The results do not time a
commitment, model proof, or recursive opening.

The legacy 16-token checkpoint used 2,978 lookup commitments. Applying
the D128 synthetic median to that same group count gives 7.65 s before
the remaining commitment and proof steps. For scale, half the recorded
BitZ end-to-end time is 6.66 s. The estimate is conditional on keeping
the legacy group count and work per group.

[The segment design](../specs/qwen3-metal-segments.md) describes the
checkpoint statement and the proof boundary. Earlier revisions are in
`4986deec1` for the Qwen3 executor and first projection proof and
`17df19dd0` for the full experimental GPU prover.
