# Akita opening chain experiment

[Akita Omega](omega/README.md) uses one standard Akita opening for both online FlashProve LIN checks. It retains the integer model and one-time commitment. On the same H100, all three builds agreed on 120 distinct Maverick inputs and the independent verifiers accepted all 360 proofs. [The service comparison](results/omega/unseen/metrics.json) measured 141.17 input tokens/s for the parallel Akita version and 142.48 for FlashProve. [Replay the Japanese reply](omega/README.md#手元の-mac-で試す) to check all 18 tokens, including the stop token, without a GPU or model weights. See [the cross-field argument](../../specs/akita-omega.md) for the assumptions and open questions about soundness.

[Public-weight H100 results and replay](sampled-weights.md) cover the FlashProve request boundary, the two Akita openings and the limits of the speed comparison. The [mathematical analysis](../../specs/akita-sampled-weights.md) gives the assumptions and error bounds.

The CPU prover folds stages A, B and C over fp64 and closes the opening
after C. Stages B and C are prepared after the preceding fold has run.
The prover hands the packed witness and commitment material to the next
stage through existing backend handles. The verifier reconstructs the
next stage's carried claims from the preceding fold.

The patch targets Akita `b2a2506e0f3b4f86321106d253c4a8521c434e99`.
From this directory, use a dedicated checkout for the experiment.

```sh
git clone https://github.com/LayerZero-Labs/akita.git akita
git -C akita checkout --detach b2a2506e0f3b4f86321106d253c4a8521c434e99
git -C akita apply ../akita-opening-chain.patch
cargo +1.99.1 run --release -- 23
cargo +1.99.1 run --release -- 21 20 --lookup-basis-cap=3
cargo +1.99.1 run --release -- 25
cargo +1.99.1 run --release --bin mix-planner
```

The runs use synthetic inputs. The 25-variable case carries a public
setup-prefix claim. The mixed 21/20-variable case compares two separate
openings against a chain with the same commitments and evaluation
claims. A regular grouped opening that takes all claims upfront is a
separate baseline.

[Summary](results/timed-summary.txt) covers the CPU runs. The original
timing and planner logs are in [results](results/), including mixed
shapes for which the planner found no compatible grouped schedule.
The archived patch includes the CPU chain and its timing instrumentation.
Its application to the pinned source was checked separately from the
earlier proof runs.

`layer-planner` screens a subset of the Qwen3-0.6B opening groups without
constructing witnesses or proofs. Run it with one of `states`, `weights`,
`exp`, `one-weight-exp`, or `weights-exp`. Optional positional arguments
override the state and MLP weight dimensions.

```sh
cargo +1.99.1 run --release --bin layer-planner -- one-weight-exp
```

See [the shape search log](results/layer-planner.log) for the cases and
search cutoffs.

To screen a 28-layer chain, specify the state and MLP dimensions and
the layer count. The aligned-attention cases pad all four attention
projection matrices to 21 variables. The rounding case adds three
K=16 digit groups of 29 variables for an illustrative pooled shift-range
lookup. This is a candidate witness layout, independent of the existing
model proof specification.

```sh
cargo +1.99.1 run --release --bin layer-planner -- aligned-attention-exp 21 23 28
cargo +1.99.1 run --release --bin layer-planner -- aligned-attention-exp-rounding 21 23 28
```

The optional arguments after the layer count are the opening-basis floors
for the first and later layers and the exponent group dimension. A repeating
row must match the full schedule and commitment profiles. The probe checks
every boundary and carry handoff and admits the selected rows into one
validated schedule catalog. It reports ideal bit-packed witness bytes,
excluding commitment state, other live tensors and allocation overhead.
See [the 28-layer search log](results/layer-planner-28.log).

## Qwen3 forward layer

The `segment` library builds a public program for a Q10 Qwen3 layer.
`qwen::Layout::compile_registered` fixes the program from the architecture,
the public rotary and lookup tables, and the registered model weight
commitment. The private `execute_registered` path fills the canonical
tensors. A committed tensor referenced by two relations has one identity
in the public program.

Arithmetic reductions use fp64's quadratic extension, compressed
sumcheck, and split equality. The public arithmetic program stores operands
as blocks of constant or strided indices and values, with an explicit block
only where the layout varies. Padding is implicit, and repeated operands
within a relation share one sumcheck column. A projection evaluates activations at the
sampled token point and weights at the sampled output-channel point.
Products with the same padded contraction width share a compressed
sumcheck. Causal attention scores are covered by disjoint rectangles and
diagonal entries. Score values stay in the prover's workspace. Their claims
reduce to Q and K evaluations and do not enter Akita directly. The attention
exponent address uses a public shift of the score gap. The
last lookup address gives zero weight and accepts the nonnegative quotient
excess. Both the low bits and the excess use native range digits. The excess
width uses the registered Q/K normalization gain bounds and the public RoPE
tables. The shifted exponent check evaluates the address from the same
one-hot selectors as the lookup. The maximum
is tied to the score at a committed row-wise binary index, with public causal
padding checked in the selection sumcheck. The maximum reduction visits only
valid sibling subtrees and keeps one folded score and selector per row. The
shifted exponent relation opens weighted radix expressions from compact row
indices and processes unpadded power-of-two blocks. The weighted-value contraction stores only the causal
prefix of each attention-weight row. Both reductions
avoid expanding the same input values for each dot product. The opening
forms keep the weights for the two axes separate. The rounded result
and range-checked digits bind the corresponding contraction. Fixed-divisor
remainders are reconstructed from the existing values and digits.
Rounded divisions use a public bound on the divisor to size the
remainder and the slack. Their digits constrain the expressions directly.
Divisor positivity is checked once for each row.
Shout commits to native K=16 one-hot chunks in separate Akita groups.
An address has up to four chunks. The read/RAF sumcheck uses address
histograms or sparse row indices, with a row sumcheck for the product of
chunk indicators at the sampled address point. Range digits are kept as
packed lane indices. Arithmetic and projection sumchecks reduce digit
evaluations to the same selector commitments using the lane weights
0 through 15. The fused selector sumcheck combines repeated claims for a
digit and checks Booleanity, Hamming weight and the allowed lanes for
each digit width. It emits one Akita opening per physical shard. The prover aggregates weights by the selected lane before the lane rounds.
The lane-round messages use those aggregates. The row rounds then use the
folded lane weights and the original sparse indices.
Padding denotes a public read of address zero and does not allocate a
live selector. Qwen3 opens only its input, registered weights, output, and
native Shout selectors. Internal integer claims are reduced through arithmetic
and contractions or authenticated by existing Shout digits. Softmax uses the
same exponential lookup for both attention sums. Projection and opening batches
use multilinear weights sampled after the claims they combine. Segment sumcheck
challenges carry no Pow. Native Akita uses its schedule's transcript policy.

`segment::akita::verify` takes the public statement and a proof. For a
forward chain, use `prove_forward` and `verify_forward` with the public
schedule selections. Input and output have dedicated groups. The next
layer reuses the preceding hidden output commitment, and Akita folds
each stage into one closing opening. The verifier's program and model
registration come from the verifier's configuration.

With the pinned Akita checkout and patch described above, the CPU tests are:

```sh
cargo +1.99.1 test --test forward_segment -- --nocapture
```

For layer zero of a bias-free BF16 Qwen3 checkpoint, export the public
layout and prover inputs, then check the grouped schedule or run the CPU
proof. The weight commitment is registered from this checkpoint.
The verification call takes only the registered statement and proof.

```sh
python3 ../qwen3_segment_input.py "$QWEN3_CHECKPOINT" /tmp/qwen3-layer-input.bin 151644 8948
cargo +1.99.1 run --release --bin qwen3-layer -- /tmp/qwen3-layer-input.bin --plan
cargo +1.99.1 run --release --bin qwen3-layer -- /tmp/qwen3-layer-input.bin --save /tmp/qwen3-layer.statement /tmp/qwen3-layer.proof
cargo +1.99.1 run --release --bin qwen3-layer -- /tmp/qwen3-layer.statement --verify /tmp/qwen3-layer.proof
```

The independent verifier uses the expected public statement as its trust
anchor. The statement pins the input, registered weights and output
commitments and includes the approved Akita schedule. The proof file
carries the proofs for that statement. Regenerate earlier statement and proof
files for proof format v16. Input files retain format `QWEN3S11`. Use `--size` to count the commitments without running
the schedule search.

The export defaults to signed 24-bit activations with 10 fractional bits.
It derives the weight width from the quantized checkpoint. The gate and up
outputs have a separate 20-bit bound, and the down projection checks the
rounded value through the difference of the two residuals. The real
checkpoint runs and their proof sizes are in
[the forward-layer log](results/qwen3-forward-layer.log). The additional
two-layer test searches for compatible grouped schedules and is opt-in
with `-- --ignored --nocapture`.

To run the 1,024-token CPU opening chain, build `qwen3-layer` once and
stream the checkpoint layers into it. The token file contains space-separated
token IDs. The 1,024-token catalog uses 17 selector groups to cover
all checkpoint layers. Its schedule is validated without running the
full 1,024-token proof.

```sh
cargo +1.99.1 build --release --bin qwen3-layer
layers=28
python3 ../qwen3_segment_input.py "$QWEN3_CHECKPOINT" - --layers "$layers" $(cat results/qwen3-v15-cpu-chain.tokens) |
  RAYON_NUM_THREADS=4 RUST_MIN_STACK=33554432 target/release/qwen3-layer --chain "$layers"
```

For the three-token run across all 28 blocks, reuse the three-token
catalog. The updated selector rows still fit its native one-hot group.
Replace `--chain 28 …` with `--trace-chain 28` to inspect the integer
ranges using the CPU checkpoint execution alone.

```sh
python3 ../qwen3_segment_input.py "$QWEN3_CHECKPOINT" - --layers 28 32 584 46933 |
  RAYON_NUM_THREADS=4 RUST_MIN_STACK=33554432 target/release/qwen3-layer --chain 28 results/qwen3-v15-schedule-3.akita
```

The prover carries the hidden values and the same hidden commitment forward.
It folds each layer's PCS claims into the Akita carry and closes once.
The verifier reconstructs each layer from its public layout and commitments.
This covers the transformer blocks from supplied embeddings to the last
block's hidden state.

Run `cargo +1.99.1 test --release --lib profile_ -- --ignored --nocapture --test-threads=1`
to measure the shifted exponent and virtual score reductions and compare
the sparse winner sumcheck with the previous square-domain implementation.
These CPU tests
do not time Akita openings or full-layer proof generation.
