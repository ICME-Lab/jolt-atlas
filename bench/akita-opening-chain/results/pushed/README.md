# Full Q10 request comparison

[tradeoff.csv](tradeoff.csv) matches 68 measured profiles of eight Qwen3-0.6B requests by case, panel, input length, prediction count, request hash and digit commitment hash. The model constants, registration and each common catalog were compared byte for byte within a case. Every recorded packet digest was checked against its file. Unavailable measurements are omitted. A blank transport column means no matched comparison was used. This is one sequence of experiments, with different variants of the same proof system. It gives no timings for FlashProve.

| Run | Prover change | Data source |
| --- | --- | --- |
| normal-0 | Original public replay | [normal](../normal/compare.csv) with state 0 |
| normal-1 | One residual and normalization group | [normal](../normal/compare.csv) with state 1 |
| causal | One shared attention group | [causal](../causal/compare.csv) |
| interval | Short checked labels | [interval](../interval/compare.csv) |
| endpoints | Recover preceding endpoints | [endpoints](../endpoints/compare.csv) |
| shared-qa/full | Shared signed words with retained model projections | [shared words](../shared-qa/full/compare.csv) |
| weighted | Weighted quadratic messages | [weighted](../weighted/compare.csv) |
| linked | Input embedding projection | [linked](../linked/compare.csv) |
| grouped | Paired and grouped trees | [grouped](../grouped/compare.csv) |
| pushed | Projected first key fold | [current run](compare.csv) |

For a cold verification, add the request length and the model constants, registration and catalog lengths to the request-specific packet. This equals the sum of all public file lengths in the experiment. The verifier needs the intended statement and registration from a trusted source. For p1001 the packet is 10,727,962 bytes, the prompt and 1,001-token prefix occupy 4,108 bytes and the reusable data occupies 441,840 bytes. The packet includes the three Akita proofs, reductions and every public hint. There is a single model-and-digits proof covering two groups, one residual proof and one attention proof. No file contains the weight matrices.

For the [shuffle comparison](../interval/transport.csv) count the compressed lengths of hints, state and qa when present. Add other packet files in full. [Weighted](../weighted/trees.csv), [linked](../linked/projection.csv) and [grouped](../grouped/grouped.csv) totals use those same settings. Reuse lengths for endpoints, shared words and the projected fold only after checking byte equivalence. The last transport column uses the [strict majority variant](../channels/transport.csv) with that same codec. No framing cost is included. Proof generation and verification timings exclude the optional transport transformation. All timings are individual macOS process observations. Peak bytes are the macOS process footprint.

[Reproduce the current proof and the two-pass counts](../../research/causal/README.md#repeat-the-projected-key-fold). [O0022](../../../../research/observations/O0022-key-fold.md) discusses the difference between local savings and total cost. For independent verification, start with [the public archives](../../research/causal/README.md#verify-public-examples-without-model-matrices) and the [grouped overlay](../../research/causal/README.md#check-the-grouped-trees). The overlay is unchanged.
