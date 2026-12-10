# Akita opening chain experiment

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

The `block-sumcheck` driver checks the arithmetic and Shout reductions of
an entire Q10 Qwen3 transformer block. From the repository root, generate
a fixture with the local Qwen3-0.6B checkpoint using Python with NumPy and
MLX installed. The fixtures contain expanded test operands and can be
large. The driver is for correctness checks.

```sh
python bench/qwen_block.py "$QWEN3_CHECKPOINT" 151644 8948 198 2308 --statement /tmp/qwen3-public.bin
python bench/qwen_block.py "$QWEN3_CHECKPOINT" 151644 8948 198 2308 --relations /tmp/qwen3-block.bin
cargo +1.99.1 run --manifest-path bench/akita-opening-chain/Cargo.toml --release --bin block-sumcheck -- /tmp/qwen3-block.bin /tmp/qwen3-public.bin
```

The sumcheck verifier reads the public relation description and
transcript, and derives terminal evaluation claims without reading the
fixture. The test driver independently checks those claims by evaluating
the fixture. Integrating real PCS commitments, sharing equivalent
polynomials across relations, and validating integer no-wrap conditions
are separate from this reduction check. Shout uses a single sparse
selector over the address domain in this CPU driver.

The linked fixture writes a companion `qwen3-block.qa` file. The driver
commits the shared Q/K/V/O tensor once with Akita and checks the linear
claims from both the producing and consuming relations against that
commitment. It also passes the terminal point and value directly between
the linked arithmetic sumchecks, including the rounded attention quotient
and its weighted-value contraction. Other terminal claims in this driver
are still checked by the direct fixture oracle.

Generate the public statement independently from the verifier's model
configuration and token count. The statement contains relation descriptions,
coefficients, lookup tables, and public rotary coefficients. The expanded
witness fixture must match its schema. The shared commitment also binds
the attention scores, softmax addresses and weights, denominator, and the
operands at the RoPE boundary. Shout selector authentication and terminal
claims outside this shared commitment still use the test oracle.
