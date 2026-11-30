# Qwen3 proof generation on Metal with Akita

Design the Qwen3 proof as a standalone Metal pipeline. Akita is the PCS.
Define the model relations, transcript, proof format, evaluation order, and
device layout for this pipeline. Existing Jolt Atlas operators, graph
interfaces, proof bytes, commitment grouping, and code structure impose no
compatibility requirements. Follow FlashProve's GPU-resident model proving flow. The CPU encodes dispatches
and drains completed proof records. Derive and consume all intermediate
Sumcheck points and evaluations on the GPU. The independent CPU verifier
runs on a completed proof and supplies no inputs to the prover.
The crate keeps its Rust in `src/lib.rs`, its kernels in Metal, and the approved
Akita crates in tests only.

## Public statement

Given a particular fixed-point Qwen3 checkpoint, input tokens, and the
positions and token selections to certify, prove the corresponding model
execution and selection rule. Bind the checkpoint identity, quantization,
public tables, input and padding, output positions and selection rule before
drawing any model challenges. Use a specified tie-break for greedy selection.
Only the claimed token selections are public outputs. The verifier checks the
selection against the full vocabulary through the output-head relation.

The model proof uses the Akita q128 field. For each opening, select an admitted
Akita schedule for the new witness layout. Catalog rows are admission data,
so existing rows constrain only the shapes they actually cover. If the new
layout needs other shapes, it needs schedules admitted by Akita's parameter
policy for those shapes. The verifier derives the accepted schedule and
message lengths from the public statement. A proof may not choose its own dimensions,
degree bounds, commitment groups, or grinding parameters. This design does not
provide zero knowledge.

### Qwen3-0.6B arithmetic

The implemented trace uses 14 fractional bits. Weights are rounded to
nearest with ties away from zero when loading BF16. Projection dots are
accumulated in signed 64-bit integers and rounded once at rescaling.
RMSNorm divides by the integer square root of the rounded mean square
plus 268 in Q28. The projection output and the final inverse-square-root
attention scale (1,448 in Q14) are rounded separately. RoPE uses public
Q14 sine and cosine values at the model's fixed positions. SiLU and
negative exponential use a grid of 1/256, with Q14 and Q24 outputs
respectively. Exponential differences that round to 16 or above contribute zero.
SiLU uses zero or the input outside the table. The greedy output head
rounds logits before comparing them, with ties resolved by token ID.
Accepted activations have absolute value below 2^28 in Q14 units.
These operations define the fixed-point statement for the trace.

### Residual-stream RMSNorm

The normalized input to each MLP or attention projection is evaluated at (t, c). The existing
division Sumcheck returns a numerator and remainder at (s, c). Both claims
use the same channel point c. Metal commits to the rounding witness with
channels inside each column and a public token row per set of columns.
Opening at c therefore gives a quotient and remainder evaluation for each
row. The verifier uses the public interpolation weights for t to reconstruct
the normalized input. With the weights for s it reconstructs the remainder and
the numerator minus the remainder, multiplying each row's quotient by that
row's authenticated divisor. The division Sumcheck and the residual fanout
Sumcheck stay unchanged.

For quotient q, remainder r, divisor D and B = 2²⁸ − 1, the committed digits
encode q − p + Bn, Bp − n − q, 2r + D − 1 + p and D − 1 − 2r + n.
The nonnegative flags p, n, z sum to one. The first two distances enforce the
quotient's sign and bound. The last two constrain the remainder, including
ties for either sign and both divisor parities. The verifier checks the
linear constraints at c for each row. The numerator identity ties 2r to
twice an integer for bounded integer operands without field wraparound.

A 4,096-entry column holds four hexadecimal digits for each of the 1,024
channels. Its two extra coordinates are 16/17 and 256/257 in the field.
After multiplying by 4,369 the evaluation yields the four digits weighted
by 1, 16, 256 and 4,096. Each distance uses two such columns, and each flag
uses one. Akita authenticates all eleven columns per row at the same point.
The selected final-layer MLP rows use the greedy groups' variable-divisor
digits. The first layer's attention input is public and checked directly.
Each inner block's archive pairs its MLP normalization with the next layer's
attention input normalization. They have distinct channel points and openings.

In the final attention layer, each requested token already has a public
query-head sum of squares and a seven-coordinate point from the RoPE
reduction. For each of its 16 heads, use that point for both the normalized
value and the division remainder. The Metal normalization kernel writes
37 address digits per channel, adjacent to the other variable-divisor
witnesses in the greedy groups. Both parties extend the greedy transcript
with the seven channel coordinates, normalized value, sum of squares and
remainder for every selected query head. Five coefficients per head then
combine the two evaluations, the sign partition and the range identities.

## Data and execution

| Data | Representation | Lifetime |
| --- | --- | --- |
| Public weights and tables | Exact fixed-point weights packed by signed limbs where profitable, public LUTs, shared setup prefixes | Shared across layers or requests as appropriate |
| Residual checkpoint | One fixed-point activation at each layer boundary | Forward pass through reverse consumption of its layer |
| Layer arithmetic | Matrix tiles, row statistics, shared K/V per KV head | One layer or tile |
| Lookup and range witnesses | Packed K16 addresses in canonical PCS order | Commitment through opening of their group |
| Recursive witness | Packed signed digits in canonical schedule order | One fold and its successor |
| Sumcheck working values | Reused field buffers, with known factors represented by their axes or generating parameters | One relation |
| Transcript, live evaluation claims and proof messages | GPU state, field scalars, and bounded output buffers | Across dispatches, with completed proof bytes drained in protocol order |

Compile the execution plan from public shapes and selected catalog rows.
The plan fixes buffer sizes, layouts, reuse points and the order of GPU
dispatches. GPU-produced values can change the arithmetic within the plan.
They do not tell the CPU which relation to execute next. Encode contiguous
parts of the plan in ordered Metal command buffers. Wait on the CPU for
output-buffer reuse and final completion. The GPU produces complete proof
records, including variable-length nonces, in ordered output slots. The host
can write drained records and report failures without reading challenges,
partial sums or entire working tensors. Bound outstanding buffers to limit
memory and backpressure.

### Forward execution and witness commitments

1. Run the fixed model from embeddings through the output head. Use tiled
   integer matrix multiplication with exact accumulation and rescaling.
   Tile the causal region by valid query/key blocks and share K/V across GQA
   heads. Generate the rounded output and required witness data in the tile
   that computes them. Write addresses directly into the packed PCS layout.
2. Accumulate each Akita commitment by its planned blocks. Once its group is
   ready, compute the public payload and store the compact witness and
   opening hints on the GPU. Stage only the state required by later opening.
   The model transcript absorbs the complete ordered commitment list before
   drawing challenges that query committed data.
3. Keep layer boundary residuals in GPU memory for deterministic replay. In
   the reverse pass, reconstruct the working activations for one layer from
   its checkpoint and discard them once its consumer claims are reduced.
   Reuse the committed packed witness columns. This trades one local replay
   for removing the lifetime of full projection and attention trace tensors.

### Model relations and batching

The model proof has an output-head segment, repeated Transformer layer
segments, and a public embedding boundary. The layer segment places MLP,
normalization, attention, and residual relations in reverse dependency order.
Build each segment around contractions over its shared axes. Each segment
takes evaluation claims of its output at its boundary and produces claims of
its input. Bind the segment shape and expected transcript messages before
sampling the challenges that use them.

For products that share a token-axis point and become ready together, the
round message is formed directly from a weighted sum of products over that
axis. A kernel reads the operands for several compatible products, applies
their batch weights and reduces their contributions to one polynomial.
Mixed anchors keep their individual equality factors. Feature and head
axes get their own contractions when the remaining constraints require
them. This adopts the organization behind FlashProve's token Sumcheck at
the level of the model proof. The batching expression follows the actual
Qwen3 constraints.

The output head binds token selection against the full vocabulary in tiles.
Public weight, embedding and RoPE evaluations close against known data.
Nonlinear lookup and fixed-point remainder claims close against packed
witness columns through Akita. Lookup evaluation binds the table value,
address, and the validity and support constraints for the chosen encoding.
Choose the integer rounding and lookup rules as part of the versioned
Qwen3 statement. The actual checkpoint's outputs are evaluated against those
rules before making any model-equivalence claim.

Resolve fanout at the producer. Batch already-bound claims with independent
transcript weights and the respective equality factors. At a shared point,
combine the claims directly. For distinct points, combine the weighted
relations, deriving a common point by a sound evaluation reduction where
necessary. Never equate distinct evaluations or use a hidden-state commitment
as the connection between layers.

Choose groups and shared evaluation axes together. Q/K/V and gate/up reuse
the same contracted input when its evaluation coordinates agree. Attention
uses the same causal tiles for QK rounding, Softmax and the weighted sum of
V. The output and Softmax row constraints carry independently sampled batch
weights. Compute contributions from multiple heads or compatible relations in
parallel, then reduce them into one round message only where they share the
round domain and transcript timing.

Only compatible committed columns share an Akita opening. Where the model
chain leaves different points, reduce the evaluation claims onto the opening
point prescribed for that group. The reduction begins after the original
claims are bound and ends with a claim tied to the same commitments. The
commit partition is fixed from public shapes before forward execution. Every
witness column must have an admitted group and a verifier-visible route to
authentication. A workload without such coverage fails admission.

For committed columns P_j and their bound claims v_jk = P_j(r_jk), draw an
independent batching vector and reduce the weighted sum of the v_jk through
one Sumcheck over the group domain. Its summand is the sum of
P_j(x) * sum_k beta_jk * eq(r_jk, x). At the final point s, the verifier
evaluates the public equality combinations and uses the P_j(s) values returned
by a single grouped Akita opening. A group that already shares an opening
point skips this reduction. The same calculation resolves fanout of an
uncommitted tensor by passing one P(s) claim back to its producer.

## Akita commitment and recursive opening

The commitment path consumes the witness's packed blocks directly. Compute
inner images, assemble each scheduled outer slice, then apply native
compression for the admitted payload mode. Build public keys once per
required shape from shared setup prefixes. Keep each public commitment and
only the opening hint needed to avoid repeating expensive work.

The model transcript binds the ordered commitments, points, and values.
Provide that statement at the boundary of Akita's specified transcript
and shape-directed proof format. This boundary lets the model proof choose
its own batching and message layout. Akita keeps its own commitment and
opening equations, parameter admission, and challenge order.

For each admitted opening group, run the complete schedule on the GPU:

1. Bind the existing commitment and its opening claim. Generate the scheduled
   fold challenges and compute source partial evaluations and response
   coefficients. Respect each role's ring geometry, live block count,
   projection map, and slice boundaries.
2. Emit the packed successor in the canonical Z/E/T layout, with compression
   digits and quotient digits only where the schedule calls for them.
   Generate digit blocks as their source values become ready, feeding the
   successor commitment without a field-width copy of the whole witness.
   Commit the successor before drawing the challenges that check it.
3. Carry the native range and norm proof output into Stage 2. Generate public
   linear weights at their point of consumption from opening factors, public
   setup, row weights and ring powers. Preserve the difference between
   quotient lifting and reduced evaluation. Do not construct a dense
   relation matrix. Treat each restricted equality factor as the MLE of the
   restricted Boolean table. Fuse the linear relation, opening consistency,
   range image and scheduled compression constraints into Stage 2. Follow
   the scheduled setup contribution, including its separate Stage 3 opening
   claim where applicable.
4. Hand the new commitments, points and evaluations to the successor while
   the transcript remains on the GPU. Release the prior level's buffers
   when the successor owns the last values needed from them. At the terminal
   level, emit the canonical response and close the scheduled consistency,
   norm, ring and evaluation checks in the verifier.

Commitment and opening cannot be parallelized across transcript dependencies.
Parallelize coefficient work, independent ring products and preparation of
workspace with no dependency on the next challenge. Never move a challenge
before its commitment or replace the native transcript order to gain overlap.

## GPU work within a relation

FlashProve's token Sumcheck uses batched terms, in-place/pending folds, and a
resident final set of rounds. Adopt the same data-flow principles for the
model relations and PCS, while deriving Akita messages from its own equations.

- Large rounds read compact operands and generate field values only when the
  consumer needs them. Combine the pending fold with the coefficient
  calculation, write only values read by a later round, and use fixed scratch
  areas. Once a domain fits in a threadgroup, finish the dependent rounds in
  threadgroup memory. Use multiple threadgroups for the early domain rather
  than serializing large reductions into a single group.
- Treat equality factors, padding, constant coefficients and fixed tables as
  structured inputs. Generate a relation weight from its parameters at first
  use, with a compact cache or folded state for reuse. A dense field vector
  is reserved for a genuinely folded operand whose later evaluations need it.
- Use the same physical tiling for packing, multiplication and downstream
  contractions. Select layouts by the total reads and writes across these
  consumers. One command-buffer submission alone is not a throughput metric.

[FlashProve token Sumcheck](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/token_sumcheck.cuh) ·
[FlashProve proof format](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md)

## Resource admission and finished result

Compute a live-byte budget for each dispatch interval before allocating GPU
buffers. Include resident weights, cached transforms, saved activations,
packed commitments and witnesses, both recursive levels at their overlap,
working field arrays, and in-flight proof output. The model profile is
admitted only if its largest live interval fits the memory budget and each
buffer/index range fits Metal. Size groups by complete schedule cost, including
every successor, rather than by root size alone. For the catalog example with
16 variables, a single polynomial expands from 65,536 values to a 943,808-slot
successor, while 47 polynomials go from 3,080,192 total values to 2,983,680
successor slots. These are schedule counts, not predictions of system RAM or
time. At 1,024 padded tokens and width 1,024, keeping 28 i32 residual
checkpoints costs 112 MiB before weights or any proof work.

The deliverable is a proof over actual Qwen3 weights and tokens that the
independent verifier accepts from public inputs and proof bytes. The verifier
reconstructs the public plan, checks the complete model and PCS transcript,
rejects missing or extra records, and closes every claim against public data
or an authenticated opening. Production keeps zero external Rust dependencies.
Measure total elapsed proof generation and peak live memory on the Mac,
including output selection and writing. Report forward execution, reverse
relations, commitments and complete openings alongside the total, with
overlapping times distinguished from elapsed time. Compare to BitZ only with
the same model, tokens and selection statement. FlashProve's H100 timings
describe a different machine and workload. [FlashProve measurements](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/guide/performance.md)
