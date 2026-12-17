---
id: O0311
from: [I0599, I0603, I0606, O0305, O0307, O0309, F4058, F4059, F4060, F4061, F4062, F4063, F4064, F4065, F4066, F4067, F4068, E04281, E04283, E04284, E04285]
keywords: [verifier completion, Akita, SHAKE256, Keccak, duplex, proof of work, conditional probability, transcript]
---

# Where the verifier gets its random challenges

A staged copy of the [reader](../../qwen3-proof/src/device.rs) with the locked spongefish 0.8.0 implementation counted input, output and permutations. The [capture and reconstruction](../../bench/akita-opening-chain/research/qwen3-soundness/README.md) cover all 18 distinct packets from the [paired GPU run](O0309-paired-device.md), including both single formats. Byte counts and predictions match the uninstrumented application. Strict disagreements remain disagreements. The measurements concern the public verification path.

## Native channel

The live native verifier uses the overwrite duplex in spongefish, a 200-byte state with a 136-byte rate and Keccak-f[1600]. The use of SHAKE128 in the session identifier does not describe this channel. An interval here comprises nonempty outputs with no intervening nonempty input. Across 34 lanes and 102 frames the [trace](../../bench/akita-opening-chain/results/qwen3-soundness/native-channel/duplex.csv) has 40,768 intervals, 81,536 squeezes and 95,829 permutations. Permutation counts can vary even for equal dimensions and output lengths.

Every [recorded interval](../../bench/akita-opening-chain/results/qwen3-soundness/native-channel/streams.csv) has two squeezes. The first reads eight bytes for the work check. The next reads the challenge. The count agrees with the number of charged work sites at each dimension 23 through 30, 3,125 in the combined catalog. Repeated captures for the same dimension agree on all output sizes. A second [typed trace](../../bench/akita-opening-chain/results/qwen3-soundness/native-channel/gates.csv) checked the [grinding cursor](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-types/src/transcript_grinding/replay.rs#L607-L625) around each actual call. The site, kind, work bits and nonce width agreed with the plan at every index. Every call absorbed an eight-byte word, squeezed eight bytes, passed the check and was followed by a separate challenge squeeze. Of the 40,768 checks, 38,646 had at least two work bits. All 32-byte bindings within each packet differed. The move, duplex and stream tables reproduced exactly. These checks establish the observed schedule. They leave the conditional algebraic losses and freshness for arbitrary transcripts open.

The [grinding model](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/specs/transcript-grinding.md#security-model) separates the two logical requests. A single ideal random stream would suffice provided each new attempt has a uniform pass prefix and its challenge has the required pointwise mass bound conditional on the prefix and history. [F4063–F4066](../Akita/LaneBudget.lean) allow an aborting decoder for this one-sided event. The first eight bytes need not be followed by another physical permutation. The trace alone cannot establish the required idealization.

## Logical completion

Each lane starts with one application hash of the public request and pin. Its first seal uses 1,024 leaf hashes and a final digest. Charge all of these even for repeated inputs. Add one XOF request per draw and one per bulk chunk. The [observed counts](../../bench/akita-opening-chain/results/qwen3-soundness/native-channel/observed.csv) match the reconstructed field and byte schedules, including framing.

| Request and format | Application calls | Native intervals | Native permutations | Application plus all native squeezes |
|---|---:|---:|---:|---:|
| 1,001 targets, original | 262,843 | 1,217 | 2,855 | 265,277 |
| 1,001 targets, independent | 263,221 | 1,217 | 2,853 | 265,655 |
| 1,001 targets, pair | 526,442 | 2,434 | 5,706 | 531,310 |
| 1,024 targets, pair | 526,446 | 2,434 | 5,707 | 531,314 |

The [56 shape envelopes per format](../../bench/akita-opening-chain/results/qwen3-soundness/native-channel/logical.csv) take the maximum live lengths for each padded dimension and target height. Within each shape these counts are nondecreasing in the two lengths. Counting each native interval once gives a maximum of 528,880. Counting both reads gives 531,314. This supports the 2²⁰ reserve for these logical requests for one verification. It excludes setup, session derivation, registration, extraction, primitive operations inside a hash, and arbitrary extra verifications. It gives no limit on work done by an adversary.

## Interpretation of the older stress test

[Candidate selection](../Akita/CandidateChoice.lean) supplies a sufficient within-lane interface for the [two-hit experiment](O0307-query-budgets.md). It leaves the actual prefix and binding premises open. In that hypothetical model, with n = 2⁶⁴ + 2²⁰, q = (2⁶⁴ − 59)², and d = 10, the two-hit term alone is about 2⁻¹²²·³⁶. The [remaining error allowances](../../bench/akita-opening-chain/results/qwen3-soundness/native-channel/headroom.csv) in multiples of n²/q² are 13, 77, 205 and 268,435,405 for residual exponents 122, 121, 120 and 100. Replacing the reserve with either maximum above leaves these integers unchanged.

These residual exponents describe the probability bound after the specified queries. The [SNARK work-factor convention](https://a16zfrontier.com/posts/article/snark-security-and-performance) uses the entire work versus success curve. Under a linear benchmark, a 120-bit work target requires a residual exponent of 56 at 2⁶⁴ units of work. The stronger stress test cannot by itself justify a requirement for two lanes.
