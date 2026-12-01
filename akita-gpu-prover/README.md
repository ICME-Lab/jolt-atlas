# Qwen3 Metal execution and Akita proof development

`Checkpoint::load` reads a Qwen3 configuration and safetensors checkpoint.
`Executor::infer` computes selected greedy outputs with Q14 arithmetic on
Metal. `Executor::trace` also passes the device buffers for each layer to a
consumer before releasing the layer's scratch memory. Those buffers include
the input and output residuals, attention scores and weights, Q14
projection remainders, and SiLU and exponential lookup addresses.

The first Q projection has an Akita relation proof. The prover evaluates
the GPU-resident quotient and remainder at a common point and opens both
columns with one Akita batch argument. The verifier folds public inputs
and weights separately and checks the rescaling identity in the field.

Tests check full integer forward execution and the first projection proof
independently. Tight rounding constraints, the remaining model relations,
and a full-model proof are pending. The first projection uses the native
dense Akita CPU backend with Metal witness preparation and evaluation.

```sh
cargo test --manifest-path akita-gpu-prover/Cargo.toml
```

See [the segment design](../specs/qwen3-metal-segments.md) for the proof
statement and end-to-end acceptance criteria. Commit `a76c829d7` preserves
the archived Sumcheck prototype. Commit `17df19dd0` preserves the older
end-to-end GPU prover and its benchmark record.
