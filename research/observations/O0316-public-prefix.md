---
id: O0316
from: [I0165, I0170, I0562, I0599, I0604, I0611, O0029, O0036, O0262, O0305, O0309, E04318, E04320, E04321, E04331, E04333]
keywords: [Qwen3-0.6B, proof size, verification, communication, public data, reversible transport, head energy, row mass, H100]
---

# Public prefix accounting on the strict CUDA packet

The [run 69 packet set](../../bench/akita-opening-chain/results/qwen3-soundness/paired/verified.csv) has 18 distinct entries. This comparison is against the same request and registration under each profile. The example is basefresh, the [original 1,001-decision proof](O0309-paired-device.md) for 24 prompt tokens. Each source position predicts the next ID, so 1024 positions cover these 1001 decisions. A self-contained transcript additionally needs the request and the public registration.

## Measured bytes

[Independent parse](../../bench/akita-opening-chain/research/qwen3-packet/disclosure.py) of the [full packets](../../bench/akita-opening-chain/results/qwen3-packet/sizes.csv) matched all hashes and profile boundaries. The [transport](../../bench/akita-opening-chain/results/qwen3-packet/transport.csv) splits the original rows, transposes byte planes and encodes sorted indices as differences. It then applies Zstandard 1.6.0 at level 7 to each group. All bytes after the first seal are unaltered. The existing verifier consumed each original byte string after decompression.

| Channel | Before | After |
|---|---:|---:|
| Direction rows | 1,225,728 | 597,777 |
| Sparse predecessor changes | 56 | 69 |
| Direction high words | 36,864 | 9,230 |
| QKV corrections | 2,853,798 | 406,910 |
| Q/K energies | 5,505,024 | 2,642,684 |
| Attention crossing triples | 4,587,520 | 1,150,357 |
| Final hidden outputs | 2,050,048 | 1,572,596 |
| Gate dictionary tail | 1,177,236 | 194,476 |
| Vocabulary evidence | 1,168,812 | 380,236 |
| Early root and counts | 262,400 | 95,338 |
| Header | 9 | included with rows plus 48 framing bytes |
| Application after first seal | 389,808 | 389,808 |
| Native opening frames | 224,676 | 224,676 |
| Total | 19,481,979 | 7,664,205 |

The nine header bytes are included in the compressed row channel. Whole-packet Zstandard gave 11,082,260 bytes. The channel method saves 60.66% versus the original for this request. In the one-position demo the pair cost 1,105,378 bytes, 773,044 by whole compression and 823,515 by channels. On the 244-position sampling request with 151 supplied targets these counts were 5,467,977, 3,295,435 and 2,564,215. The channel experiment does not eliminate any disclosure, hashing or verifier equations. It is an offline control without new protocol bytes or device timing. See [commands and assumptions](../../bench/akita-opening-chain/research/qwen3-packet/README.md).

## Scaling and time

There are 5376 bytes of head energies and 4480 bytes of attention triples per live position. There are 1197 further fixed bytes for directions per live position, and 2048 bytes of final hidden values per supplied prediction. These terms sum to 13,368,320 bytes here. Support, corrections, tails and vocabulary depend on actual values. The Gate core also changes with padded length. In mini, just 13 source positions, its tail costs 2,318,812 bytes. A uniform bytes-per-token extrapolation would be misleading.

The [one-pass reader profile](../../bench/akita-opening-chain/results/qwen3-packet/first-lane.csv) used the separate three-worker CPU verifier. On basefresh the report recorded 718.15 ms total. Row advice took 30.51 ms, range products 196.79 ms, weighted lookup 175.34 ms and moments 203.08 ms. These broad phases include transcript work. They do not isolate square roots or the impact of a new relation. This is a single local replay and cannot rank GPU designs. The matched [device run](O0309-paired-device.md) took 654.74 ms median for the original author, including both transfers on warmed state. Only 0.39 ms of the first recorded replay was attributed to return. Reducing packet length alone is unlikely to explain a large prover speedup.

The [historical Q10 row proof](O0029-norm-rows.md) removed 2,064,384 bytes of Q/K labels from an earlier packet. [O0036](O0036-reciprocals.md) removed 466,944 bytes of residual data in another stage and reported a 1,173,286-byte packet. It also reported 4,194,304 bytes for the head alone of its cover. Check the compared format, policy, precision, public material and coverage. The protocol, verification obligations, integer function and benchmark hardware all changed. The timings in the historical records are separate observations.
