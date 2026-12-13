# FlashProve and Akita integration experiments

[Results](results/model-bridge.log) • [Earlier integer replay](integer-replay.md) •
[Field boundary](segment-check.md)

## What the experiments establish

There are two statements. The original verifier checks the published
eight-layer example with its original Goldilocks commitments. A separate
experiment on the same synthetic model binds integer product outputs
and lookup counts with Akita. The latter runs FlashProve's cubic PSC on
projected operands. The verifier still reads public intermediates, executes
nonlinear operations and reconstructs both operands. The weights come
from the local integer program. No original proof is converted across
fields. Only the original verifier makes the exact-match decision.

## Order and sharing

The original [frame](../../../FlashProve/blocks/iop/req.h) sends the first
commitments before running each segment. The [later moments](../../../FlashProve/prover/prover/chain_moments.cuh)
bind U3 and then ZZ and BZ. The [verifier](../../../FlashProve/verifier/src/vf_subproof_segment.h)
batches the claims and hands one equation to close. That operation
performs BAT and FOLD and affects the next segment's challenges. Delaying
all of close would change the transcript. A replacement must bind the
same public statement, owner, moment, array order and dimensions and
keep the order of all dependent draws. It must also account for the
weight rows carried separately and the output word.

The control observes 6,344 claims reduced to 73 terms over 5 segments.
Each of G0, A0, G1, A1 and H has three commitment moments. A0 and G1
read different arrays of G0 (M6 and M7). A1 and H read those of G1.
A reader needs the owner's original commitment. Giving it a fresh copy
would permit inconsistent values.

A possible joint reduction fixes each segment equation in its original
order and accumulates its public description. After all claims and
commitments are fixed, draw a fresh cubic mixing scalar, combine readers
of each identical source, expand cubic cells in the base basis and project
to the quadratic field. For chunks of equal size, one sumcheck can sum
over the chunk-local index while the summand sums the terms from all
chunks. The terminal check still needs every chunk evaluation authenticated.
The high-bit recombination used in the public replay tests a different
layout with a single padded vector. Neither construction establishes
equivalence to the original frame's challenge schedule.

The [planner](src/bin/segment-plan.rs) counts each owned array once and
uses three base words for U3. ZZ and BZ use one word each. It packs each
moment independently. The 48-layer inventory gives 75 moments,
24 cross-segment reads and 10,585,335,373 base words before padding.
## Source volume and residency

The [byte count](research/source-footprint.py) on the full layout for
one request gives the following [logical totals](results/source-footprint.log)
in GiB. Shared reads are excluded. Each narrow M symbol represents up
to three signed bytes. The narrow estimate charges three even for a
short last symbol.

| Source | Narrow representation | Dense base words |
| --- | ---: | ---: |
| M | 23.060 | 61.493 |
| ZZ and BZ | 4.312 | 17.247 |
| U3 | 0.127 | 0.127 |
| Before padding | 27.499 | 78.867 |

Rounding each moment to 128 MiB chunks (24 index bits) adds 6.258 GiB
for 681 chunks totaling 85.125 GiB. At 26 bits the total rises to 101 GiB.
The largest individual segment totals 1.603 GiB narrow or 4.750 GiB
dense with 24-bit chunk padding. These sums exclude weights, commitment
state and scratch space. None measure peak allocation. FlashProve's
[table layout](../../../FlashProve/prover/engine/lay.cuh) may widen rows
for marks, padding or mixed types. Its [chain](../../../FlashProve/prover/prover/chain_run.cuh)
returns previous tables during the next segment.

The [CPU replay](src/bin/flashprove-ga/replay.rs) keeps a packed field
vector and passes borrowed chunks to dense constructors, retaining all
commitment handles for the opening. Scaling this directly risks extra
copies. A joint opening must retain access to earlier values. Keep
commitments on schedule and test expanding tiles from compact backing
storage on demand. Measure host and device peaks separately, including
overlapping segments, opening state, transfers and rereads, against the
same FlashProve workload.

## Scope of the adapter

Keep the 141-product replay, regenerated lookup counts, 13 groups and
custom dot-product PSC as test fixtures only. The replay uses FlashProve
integer inference and PSC primitives but defines a separate statement.
Reuse native G, A, H, lookup, weight and verifier reductions through
doorH and close_by_frame. Port field arithmetic for the new prime.
Replace the commitment and opening operations with their transcript
dependencies, ownership and authenticated terminal checks. Direct is a
candidate reduction of the resulting equation. It does not require a
second proof of the individual model products.

## Terminal coefficient evaluation

The original terms have an explicit column vector and product-form
row factors. For an unpadded column starting at offset x within a
chunk, the weight for row j uses the bits of x+j. The
[carry calculation](research/door-terminal.cpp) processes low bits
first. Its four states track the carry in x+j and borrow in R−1−j.
Multiplication by a row factor and a quadratic equality factor takes
place in the tensor product of the two extensions. Final borrow
excludes inactive rows, and final carry assigns the next chunk.
Contraction costs O(columns × index bits) instead of visiting every
cell. The explicit columns still matter. This does not remove the
original verifier's work to construct or check these factors.

The local dump reads only the published fixture. Its coefficient
words are used as numerical test inputs under the Akita modulus.
This tests the indexing and tensor identities. Field multiplication
changes with the modulus, so these words do not authenticate an Akita
model equation.

## Public replay protocol

The [driver](research/integer-replay.py) regenerates the original integer
inputs, synthetic weights, 141 products and 24 lookup records. The
[replay](src/bin/flashprove-ga/replay.rs) binds the local records and
commitments before deriving the cubic point. Each output row is aligned
to its power-of-two width. The low address bits select an output column.
Remaining bits select the row, including the assigned offset. For each
product contract X and W against the corresponding row and column
weights and concatenate the inner dimensions. Their dot product equals
the claimed evaluation of all output cells. Public counts supply the
remaining contribution. A preliminary cubic identity check catches the
recommitted altered trace even though its final logits do not change.

[Native PSC](research/model-psc.cpp) binds the transcript digest, target
and both projected vectors as public inputs. It runs the original
FlashProve CPU prover and verifier with zero masks on 65,536 entries,
then checks a wrong target and mutations at 24-byte intervals. The
[Direct bridge](src/bin/flashprove-ga/cubic.rs) absorbs that tape and
uses one projected quadratic sumcheck. Its terminal coefficient uses
two cubic coordinates with the relation b² = 2 and no dense table on
the verifier side. Only the terminal witness evaluation needs an Akita
opening. This remains a local test with trusted files and no production
decoder. In particular, listing just the PSC, reduction and PCS bytes
omits 21,241,856 bytes of public product outputs, other replay inputs,
commitments and transcript framing.

The grouped variant allocates three chunks to each G group, one to each
attention group and one to the head, then four for lookup counts. These
are replay groups, separate from the 15 commitments of the original model
walk. Each chunk has 19 index bits. Three unused chunks in the 23-bit
cube are defined as zero. The low 19 challenge coordinates open each
committed polynomial. Four high coordinates combine the 13 values.
Changing two values to preserve the combination must fail PCS verification.

## Cost and limitations

For a column with R live rows, use stride S equal to the next power
of two above or equal to R. The low address repeats every S/gcd(R,S)
columns. Cache both carry results for each distinct low address in a
term. Track the two consecutive upper addresses independently and
update only the suffix below their highest changed bit. This handles
non-power-of-two lengths and chunk crossings without division. The
dense reference allocates an equality table for comparison only.
Measurements include the row preparations of each method and exclude
file parsing, challenge generation and the original verifier. One
warmup precedes three repetitions.

[CUDA first round](research/direct-first.cu) uses the single-vector
layout and a fixed test point. GPU-resident inputs are the output cells,
lookup counts and two small cubic factor tables. Compare materializing
a 64 MiB quadratic coefficient buffer with projecting inside the
reduction kernel. The second comparison includes recomputing coefficients
after a fixed challenge and writing both folded tables. It checks both
round scalars and every folded entry against the host. The executable
allocates both variants' buffers. The 64 MiB difference is the eliminated
coefficient array, not a measured change in process peak allocation.
Transfer, transcript, commitments and other rounds are excluded.

The unmodified scalar openings do not prove a general cubic linear
functional without reduction. A possible C optimization must expose
the appropriate linear forms at an authenticated stage of the Akita
root. The carry calculation speeds up the verifier's public factor
evaluation only. It does not authenticate the witness. Do not remove
the Direct check on the strength of a fast coefficient evaluation.

Remaining obligations include a replacement for SEND, BAT, FOLD and
the cross-link state in the live Akita transcript, honest array capture
from the CUDA model path, zero padding constraints, original weight
obligations, and end-to-end timing. No hiding or composed 120-bit claim
is made. The exact-match control's work and assumptions belong to the
original proof only.

## Reproduction

Use the pinned dependencies and Akita patch from the [README](README.md).
Run from this directory with the local FlashProve port at d2442073.
Use an ordinary account and a fresh directory for the local test data.

    d=$(mktemp -d)
    fp=../../../FlashProve
    bash research/trace-doors.sh "$fp" "$d"
    clang++ -std=c++20 -O3 -DBLK_FIELD=2 -DBLK_AKITA -I"$fp/blocks" -I../../../akita-cuda research/door-terminal.cpp -o "$d/terminal"
    "$d/terminal" "$d/terms"
    uv run --no-project --python 3.13 --with torch==2.8.0 --with numpy python research/integer-replay.py "$fp" "$d"
    clang++ -std=c++20 -O3 -DBLK_FIELD=2 -DBLK_AKITA -I"$fp/blocks" research/model-psc.cpp -o "$d/model-psc"
    cargo +1.99.1 build --release --locked --bin flashprove-ga --bin segment-plan
    target/release/flashprove-ga --integer-replay "$d"
    MODEL_CUBIC=1 target/release/flashprove-ga --integer-replay "$d"
    MODEL_CUBIC=1 MODEL_GROUPED=1 target/release/flashprove-ga --integer-replay "$d"
    target/release/segment-plan 24
    target/release/segment-plan 26
    python3 research/direct-input.py "$d"
    nvcc -O3 -std=c++17 -arch=sm_86 -DBLK_FIELD=2 -DBLK_AKITA -I../../../akita-cuda -I"$fp/blocks" research/direct-first.cu -o "$d/first"
    (cd "$d" && gzip -dc vector.gz >vector && ./first)

Use Linux CUDA 13.3 for the final two commands. CPU observations were
made on a Mac with concurrent jobs. They are single-run diagnostics
except where repetitions are indicated. Planner search and setup are
excluded from the reported opening measurements.

## A restriction on replacing Direct by ordinary openings

Consider a fixed cubic MLE point r with n coordinates outside the
base field F. Write K and L for its cubic and quadratic extensions.
Let π be any nonzero F-linear projection from K to L. Suppose the
only data-dependent information available to the decoder consists of
q ordinary L-point evaluations of the original arbitrary F-valued
multilinear table. The sites are fixed independently of the data.
Exact recovery of π(f(r)) for every such table requires
q ≥ floor(n/2). In particular, 22 coordinates require at least 11
ordinary sites in this restricted model.

Proof. Include the conjugate of each site, yielding a list z of 2q
sites. If 2q ≤ n−2, form the multilinear polynomial over L

    P(X) = ∏_{i=1}^{2q} (X_i − z_i[i]).

It vanishes on every listed site. The extensions have coprime degrees,
so K tensor_F L is a field of degree three over L. Every factor at r
is nonzero because K and L meet only in F. Multiplication by P(r)
is therefore invertible. For two unused coordinates u and v of r,
1, u, v, uv span the compositum over L. Indeed, if v lies in the
span of 1 and u, its u coefficient is nonzero, so uv supplies the
missing u² direction. The L-linear extension of π to the tensor
product is nonzero. At least one of P, P X_u, P X_v and P X_u X_v
(using the corresponding variable indices) therefore has nonzero
projected value. Split that polynomial into A + b B over F, with b
the quadratic generator. Since the polynomial vanishes on each site
and its conjugate, A and B both vanish on each original site. At
least one of π(A(r)), π(B(r)) is nonzero. The corresponding base
table and the zero table are indistinguishable from the q answers.

[Identity checks](research/opening-rank.py) exercise 128 cases including
repeated point coordinates. The argument is for exact recovery from
evaluations alone. Extra messages, restricted witnesses, transformed
commitments, an interactive reduction and authenticated inner linear
forms are outside its scope. In particular it gives no lower bound
on the number of Akita proof objects. C research should examine the
inner linear forms or a different representation. Direct uses extra
round messages and a challenge-dependent terminal point.

## Measured outcomes and integration gate

The [run log](results/model-bridge.log) records the controls and the
first failed grouped setup. Sizing setup for one batched polynomial
excluded the grouped row from the capacity scan. Sizing it for all 13
let the grouped prover and verifier complete. Swapping two commitments
and changing two endpoint values with zero net change both failed.
The single and grouped PCS payloads were 69,281 and 122,723 bytes.
The grouped layout also has 13 endpoint values, 6,123 commitment bytes,
a 920-byte native PSC and a 23-round Direct reduction. These layouts
have different padding and do not isolate the cost of batching.

Both guided plans passed catalog validation for three and 25 links.
Unconstrained search was stopped after about eight minutes. The larger
chunks save endpoint bytes but add 15.875 GiB of source padding. Both
full root output lengths exceed 2³². Verify index widths in CUDA and
the actual setup matrix size before allocating them.

Across the 73 terms the cached calculation matched dense evaluation
including 49 column crossings. Median dense, uncached carry and cached
times were 8.689089, 5.449157 and 0.227313 seconds. On the second A40
the medians for reduction plus folding were 0.724032 and 0.489760 ms
for materialized and fused versions. No full-model speedup follows
from these isolated measurements.

The next integration gate is a single clear transcript that runs the
actual model claim generators on both sides. At each first or later
commit point bind the real arrays in owner order. At close compare the
prover functional against the verifier-derived target on those exact
arrays. The prover leaves the target unset and may keep factors on the
device. Require rejection of wrong ownership, wrong target and a
changed commitment before scaling to the complete walk. A replay with
published intermediate products cannot substitute for this gate.

## Native integration boundary

Start with the existing [layout reader](../../../FlashProve/blocks/frame/req_frame.h)
and [row construction](../../../FlashProve/blocks/iop/req_rows.h).
Both ChainRun::close and ChainCheck::close call ReqRows::row. It resolves
the original owner, placement and factors. Preserve that mapping wherever
the commitment uses those coordinates. A different Akita packing would
need a checked mapping. The prover can hold factors on device and release
them after close. Its optional CHAIN_ROW_VALUE computes the target for
testing. The verifier independently derives the target in doorH.
Do not add a separate model traversal to compute this value.

The [full layout](../../../FlashProve/examples/full-size/config/layout.txt)
has 75 commit moments but 99 message groups. Summing each block's
2^(height bits + width bits) cells, counting W three times, yields
10,077,809,101 base words with life 0, 402,665,472 with life 1 and
104,860,800 with life 2. Counting a group from its owner through owner
plus life gives at most 4.577 GiB of dense logical data per segment,
including at most 0.3152 GiB from earlier owners. This counts model
reads only. Prior openings, re-encoding, padding and physical allocation
have separate lifetimes. Use CardTables::table_bytes and arena peak
accounting for physical comparisons.

Keep first/later/close/finish as scheduling boundaries. In the original
[frame](../../../FlashProve/blocks/iop/req.h), first of the next segment
opens the previous group and re-sends kept messages. BAT, FOLD and the
final proximity test depend on that protocol. Before changing retention,
check that Akita authenticates every claim on a shared source against
its original commitment through its last reader. A per-segment opening
can retain the shared source for another opening, subject to backend
support and transcript checks. Neither a single final opening nor a
new folding protocol is a prerequisite for testing this boundary.

### Identifying a retained commitment

Within one request, index a commitment by the original segment and message.
The [frame](../../../FlashProve/blocks/iop/req.h) already tracks both in
its switch plan. Its source_of operation maps a live main form to that
pair while the segment is open. Different arrays inside one message still
need their own placement in the form. Oracle numbers alone are transient.

The [trace](research/trace-doors.sh) checks each actual verifier form
against its term's original array and the bound layout, then checks the
forward lookup. It passes that same row to the original verifier because
building it again would take mask entries twice. The [checks](results/native-sources.log)
exercise distinct paths. The accepted proof uses the original field and
PCS. The shell test includes iop/req.h under BLK_AKITA. The existing
flashprove-ga CPU test commits qa once outside its reader loop and opens
it with the same private handle in both iterations. These checks do not
authenticate a native FlashProve row with Akita. That requires the actual
source commitment and a reduction using the row's physical coordinates.

## Native table openings

The [adapter](../../../FlashProve/blocks/iop/akita.h) links FlashProve
to the [Rust backend](src/native_pcs.rs). [Build and test](../../../FlashProve/prover/tests/akita.md#native-pcs-boundary)
on a Mac with the same patched Akita checkout as above. The
[checks](results/native-pcs.log) separate the model plan from the PCS tests.

### What is checked

- The verifier's own G, A and H planners run under the Akita modulus.
  The first model plan has 19 messages at 15 commit moments and three
  pending weight claims. The second has 99 messages at 75 moments and
  thirteen pending claims. Counts exclude weight openings and Direct.
- The two-message test uses the actual qa and U3 block layouts. It uses
  req_tables_host for signed bytes packed three at a time and for cubic
  cells. It releases the original engine tables immediately. The second
  equation reads the retained qa source and U3. Separate processes use
  the native channel, layout and main-form construction. The verifier
  receives public reference targets from the fixture. No evaluation
  vector or witness table is an input to that verification.
- The weight test uses member_weights_on_rows, batt_draw, batt_claim
  and tensor_below. Appending the column equality factors to each row
  tensor gives a form in exactly the low-row-bit ordering of Table::entry.
  The synthetic matrix commitment is fixed before the batch challenge.
  This does not check the identity or range of the model's weights.

### Reduction

For each source the prover sends a cubic partial target. Their sum must
equal the verifier's independently computed target. In clear mode there
are no mask runs. Each source's form, scope, commitment and partial target
are fixed before drawing three quadratic projection coefficients. For
limb l the projected weight at address j is the projection of the cubic
form value multiplied by X^l. A degree-two sumcheck over addresses sums
the products of these weights and committed base limbs. One point serves
all limbs of a source. The verifier contracts the native tensors in the
tensor product of the two extensions and checks one Akita opening for
that point. Only the prover expands full coefficient arrays. Each
variable-length packet enters the native channel via a domain-separated
digest. Partial targets are public and there is no hiding claim.

### Remaining model work

The native cp_prove driver still needs a clear request path. Its existing
setup_opening initializes the legacy weight keeper, chain_make configures
the old codes and set_up_the_shared_chain depends on LIN. A fresh model
binding must cover the same weight representation and ranges. The model
must fix the public request and output, feed all real GPU tables through
the scheduled moments, use zero mask semantics on both sides and pass
the actual doorH targets to the new verifier. The host-only Direct path
can use the existing CHAIN_L_ON_HOST factor path. Dropping nonzero mask
terms or treating the fixture targets as model outputs would be incorrect.

The CPU bridge retains host tables plus Akita sources and currently
plans setup for each binding. EngineGpu::get also stages dense words.
Measure those costs before drawing memory or throughput conclusions.
Neither plan-only exit 4 nor a passing fixture is an accepted model proof.
