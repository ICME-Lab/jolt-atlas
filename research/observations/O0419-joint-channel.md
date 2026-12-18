---
id: O0419
from: [I0778, I0787, O0311, O0417, O0418, E05556, E05557, E05559]
keywords: [joint catalog, Akita, Q4Head38, native opening, duplex channel, work bits, nonce, checkpoint]
---

# The three-group native channel in the 4B packet

The [wrapper](../../qwen3-proof/native/src/joint.rs) accepts a single [catalog](../../qwen3-proof/native/joint.catalog) row of epoch 6. It checks each commit profile against its one-group producer. The order in the opening is histogram, trace and model. Each has one 256-byte commitment, a single scalar value and respectively 26, 30 and 32 coordinates. The authenticated model precedes the request. The lead fixes the trace commitment. The histogram root and one total follow the lookup variable. In the [outer reader](../../qwen3-4b-proof/src/wire.rs) the last high coordinates combine 256 histogram values and four model values. Two further extension outputs bind the standalone session.

The wrapper calls [batched_verify](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-verifier/src/fold/verify.rs) with Lagrange basis and Check(None). The call closes its direct setup obligations and checks EOF on the verified state. The [application](../../qwen3-4b-proof/src/lib.rs) separately checks EOF. The [nonce reader](https://github.com/a16z/jolt/blob/25d87ba68bde9f4a85ac986f5487b2e7b7db2699/crates/jolt-transcript/src/verifier.rs) decodes the proof nonce before absorbing its eight-byte encoding. The absorbed length alone cannot predict compressed frame sizes.

## Instrumented replay

Run the [diagnostic copy](../../bench/akita-opening-chain/research/qwen3-4b/soundness/channel.py) on the five packets in O0418. Compare the report with the unmodified reader and use the independent outer tape to check all 32 bytes of each session binding through the final digest. The history lane repeated as the first lane of the pair. The remaining four bindings were all distinct. At each joint verification reconstruct permutation counts from the input and output lengths. Compare the [planned runs](../../bench/akita-opening-chain/results/qwen3-4b/soundness/joint.csv) with the observed kind, site, work bits, nonce width, nonce absorption, check and challenge lengths. This uses the work plan computed by the pinned verifier itself.

All six lane traversals had the same plan and challenge lengths. There were 421 work checks, each reading eight bytes from the sponge. Each was followed by one challenge squeeze except for the first fold where one check preceded three successive squeezes of 2048, 8192 and 8256 bytes. Among the 2034 expanded entries there were eight fold response counters, 1605 fold group entries, eight fold work checks and 413 other work checks. The observed 844 squeezes returned 53928 bytes per lane. The [frame records](../../bench/akita-opening-chain/results/qwen3-4b/soundness/channel.json) show 886 absorbs per lane, 88128–88256 absorbed bytes and 1152–1153 permutations at rate 136 and width 200.

## Reproduction

Use the release build prerequisites and a local copy of the locked spongefish 0.8.0 crate. Set CARGO_TARGET_DIR to an absolute external path if desired. Run from the checkout with Python assertions enabled.

```sh
base=bench/akita-opening-chain
out=$(mktemp -d)
python3 -B "$base/research/qwen3-4b/soundness/channel.py" \
  "$HOME"/.cargo/registry/src/*/spongefish-0.8.0 "$out" > "$out/channel.json"
for name in channel.json joint.csv; do
  cmp "$out/$name" "$base/results/qwen3-4b/soundness/$name"
done
```

The measured ordering says nothing about freshness against arbitrary queries. Counting work sites or reading the planner's loss factor alone does not prove a security bound. [The Akita analysis](https://opencryptology.org/2026/1983/text) requires a schedule and setup satisfying its conditions and a specified random-oracle experiment. Among the obligations in I0787 are the relation of that experiment to this channel and the timing of the two application commitments. Agreement at a scalar opening does not itself fix an earlier full trace or require the extra application word ranges.
