# Architecture and model registration

## Statement and acceptance criteria

The proof binds a public prompt and response to the registered integer model, decoding policy and stopping rule.

The GPU processes the supplied sequence in one causal pass, often called teacher forcing. The last prompt position predicts the first response token. Each later prediction can see only the prompt and earlier response tokens. The final response token is checked but never needed as input. That gives 24 + 1,001 − 1 = 1,024 input positions.

- `verify` accepts only if all tokens match and the response ends on a permitted stop token or reaches its limit. An earlier stop fails.
- `report` verifies the predictions, match count, first mismatch and stopping decision. A valid report can say `generated=false`. A mismatch does not skip the rest of the supplied sequence.

The public request contains nonempty prompt and response token lists, a length limit and a decoding policy. Greedy decoding chooses the highest score, breaking ties by lower token ID. Sampling uses the proven top 20, temperature 0.7 and a cumulative probability cutoff of 0.8 within those 20. A public seed and key determine the SHA-256 random stream so the CPU can reproduce each choice.

The claim starts at token IDs. It covers the registered integer model, not tokenization, factual accuracy or exact agreement with floating-point Qwen. Request data is public. The protocol makes no zero-knowledge claim, and the binaries have no established end-to-end security rating.

## Prover and verifier

1. Registration converts the pinned checkpoint to integers and commits to the weights with Akita. The verifier pins the registration independently.
2. The GPU runs all 36 layers, constructs the witness and executes the Fiat–Shamir transcript. A single Akita opening covers the model, signed execution trace and weighted lookup histogram.
3. The Rust verifier checks the reductions and opening, then applies the decoding policy and stopping rule using only the registration, request and proof packet.

## Which model is fixed?

[Registration][spec] splits the checkpoint into 512 × 512 tiles. Input embedding and vocabulary scoring share 1,485 tiles. Each of 36 layers adds 385 in Q, K, V, O, Gate, Up, Down order. The first four are attention projections and the last three belong to the feed-forward network. Padding gives 2³² signed model words.

The 911,660-byte registration includes the source digest, 911,356 bytes of integer constants including 54 signed Up corrections, and a 256-byte commitment root. The verifier independently pins SHA-256 `7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153`.

The host submits token IDs and enqueues a fixed [CUDA Graph][cuda]. The GPU checks the model commitment at startup. Each replay evaluates embeddings, normalization, attention with rotary position encoding, feed-forward blocks, residual updates and vocabulary scores.

## Joint opening across three tables

The [sum-check][sumcheck], [GKR][gkr] and [matrix reductions][matrix] terminate in claims on the registered model, the signed integer trace and the weighted lookup histogram. A [joint opening][opening] under [Akita][akita] authenticates all three at their respective evaluation points.

[spec]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/specs/qwen3-4b-proof.md
[cuda]: https://developer.nvidia.com/blog/cuda-graphs/
[sumcheck]: https://doi.org/10.1145/146585.146605
[gkr]: https://doi.org/10.1145/1374376.1374396
[matrix]: https://arxiv.org/abs/1304.3812
[opening]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0733-three-claims.md
[akita]: https://eprint.iacr.org/2026/1983
