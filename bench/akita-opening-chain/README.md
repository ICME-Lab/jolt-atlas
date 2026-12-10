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
