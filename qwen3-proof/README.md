# Qwen3-0.6B inference proofs

This research implementation proves a complete supplied token history against one registered integer model. It runs separately from the ONNX workspace. A CUDA author on an H100 produces a binary packet. A Rust reader on another computer verifies the packet with the request, a 1,018,103-byte public registration and an independently trusted SHA-256 pin.

Use `check` to require an exact response and stopping boundary. Use `verify` to learn which predictions agree. A successful evaluation can include mismatches. The proof is public and discloses intermediate values. This code has no audit, hiding guarantee, proof of the checkpoint conversion or end-to-end security bound.

## Reader only

Use a little-endian 64-bit host, rustup with Rust 1.99.1, a C toolchain, curl, tar and Python 3.11 or newer. Run the commands in this directory. [build.sh](build.sh) fetches the pinned [Akita revision](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99), verifies the archive and applies the signed-storage patch. Cargo uses the included lockfile. These examples assume the default Cargo target directory.

```sh
unset CARGO_TARGET_DIR
./build.sh -p qwen3-proof --bin qwen3-proof
reader="$PWD/target/release/qwen3-proof"
pin=230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c
"$reader" check device.reg "$pin" request.json answer.proof
```

Obtain the registration and packet from the author, supply the expected request yourself and authenticate the pin separately. The pin above belongs to this exact device profile. Check the exit status even when the reader prints JSON. Each valid statement reports zero-based `first_difference`, the full predictions, `matches`, `boundary` and `generated`. A strict mismatch can print a valid evaluation and then exit unsuccessfully. No GPU, model directory or author setup files are required to verify.

## Build the author

The host setup also needs NumPy and patch. [device/akita-cuda](device/akita-cuda) contains the CUDA library sources, Makefile and layout generator from tree `75ff960192d10e8c86cd2250e402a1f981b55a40` (the original project's `5c9cb0010026c78c972e894175a43ea9774af5ad:akita-cuda`). [device/prepare.py](device/prepare.py) copies these files into the build directory before applying [round-work.patch](device/round-work.patch) and [signed-roots.patch](device/signed-roots.patch). No sibling checkout is needed. The separate Cargo `cuda` feature is for an older mixed execution path.

Start with an empty `work` directory. Use [the pinned BF16 checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors). [prepare.py](prepare.py) requires SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`. Keep private histories and the model outside Git.

```sh
set -eu
unset CARGO_TARGET_DIR
./device/build.sh host
reader="$PWD/target/release/qwen3-proof"
mkdir -p work
python3 prepare.py /path/to/model.safetensors work/model
"$reader" register-device work/model work/device.reg > work/pin
pin=$(cat work/pin)
test "$pin" = 230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c
cp examples/one.json work/request.json
"$reader" encode work/request.json work/request.ids
```

On the H100 host use CUDA 13.2, nvcc, a supported C++17 compiler, GNU Make, cuBLAS and OpenSSL 3 libcrypto. If the machines differ, copy `device/`, the prepared `build/akita-cuda/`, `build/plan/`, `work/model/tiles.bin`, `work/device.reg`, `work/request.ids` and `work/pin` containing the previously checked pin to the same relative paths. Compile the device binary there. Always use a fresh output path.

```sh
./device/build.sh cuda
pin=$(cat work/pin)
(
    cd build/plan
    ./author ../../work/model ../../work/device.reg "$pin" 1 1 1 single \
        ../../work/request.ids ../../work/answer.proof
)
```

Return `work/answer.proof` to the reader. The synthetic [one-token example](examples/one.json) predicts token 14582 from token 1.

```sh
target/release/qwen3-proof check work/device.reg "$pin" work/request.json work/answer.proof
```

## Request and replay

```json
{"prompt":[1],"response":[14582],"policy":"greedy","limit":1}
```

Both arrays are nonempty. IDs range from 0 to 151935. The author arguments after the pin are `T R K single|split`, followed by one or more `input.ids output.proof` pairs with the same shape.

- `R` is the response length. `R ≤ limit ≤ 1024`. The boundary requires no earlier stop. The final token must be a stop (151643 or 151645) unless the response reached the declared length.
- `T = len(prompt) + R − 1 ≤ 1024`. The last response token is included in the statement. Input rows exclude it. Every prediction uses the supplied preceding tokens even after a mismatch.
- `K=1` selects greedy. `K=20` selects a public tape such as `"policy":{"sample":{"seed":2979,"key":996}}`. Both parameters are unsigned 32-bit integers. [policy.rs](src/policy.rs) uses a 0.7 temperature and 0.8 mass cutoff on the top 20. The verifier reconstructs the choice. Seed fairness is outside this claim.
- `single` and `split` choose one modular word or two 32-bit chunks per accumulator coordinate. They produce identical packets on matched runs.

[The input codec](src/device.rs) writes six little-endian u32 words (prompt length, R, limit, policy number, seed, key), then both ID arrays, padded with zero to an eight-byte boundary. Greedy uses three zero policy words. Sampling uses number 1. For repeated service append more pairs to one invocation. Check each replay status and the process exit code. A rejected device request yields zero bytes. A file or preparation error terminates the command.

## Experimental verification profiles

Use the default commands for the original format. To test the [H100 comparison](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0309-paired-device.md), select the profile on both sides. The suffixes `single` and `split` keep their accumulator meanings.

| Author argument | Strict reader | Evaluation reader | Packet |
|---|---|---|---|
| `single` or `split` | `check` | `verify` | Q3cuda01 |
| `vectors-single` or `vectors-split` | `check-vectors` | `verify-vectors` | Q3cuda02 |
| `pair-single` or `pair-split` | `check-pair` | `verify-pair` | Q3pair02 |

The caller chooses the required profile from trusted policy. Do not fall back to an easier check on rejection. All three profiles use the same pin, complete history, policy decisions and stopping condition. Vector entries replace the equality vectors in the final hidden channel and in the time and channel components of the update test. The reader sets padded time entries to zero. The three native opening groups are unchanged.

The pair packet starts with `Q3pair02`, followed by little-endian u32 lengths of the lead and the first complete vector proof, then the first proof followed by the second suffix. The reader re-parses the seal boundary in both lanes, enforces their order, checks all six openings and requires EOF for each. The GPU captures the suffix once and replays it twice. The second run uses a distinct transcript start. The shared header carries no security level.

These profiles are research controls. Neither the [conditional probability budget](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0307-query-budgets.md) nor the [published lattice cost model](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0308-lattice-assessment.md) establishes an end-to-end security level for these packets.

## What the reader checks

The source of truth is the [integer reference](src/forward.rs), [arithmetic rules](src/arithmetic.rs) and [reader](src/protocol.rs). This is the once24 profile of Qwen3-0.6B. It is a quantized model, so verification does not imply BF16 equivalence.

1. Load the tied embedding with 10 fractional bits and initialize the residual with its code times 2²⁴. Use signed nearest rounding with ties toward positive infinity, `rn(x,d) = floor((x + floor(d/2))/d)` for positive `d`. At each of 57 direction boundaries take the first grid point `d` for which `h = rn(x,d)` gives `2d〈x,h〉 − d²(‖h‖² + R²) + 4295·2⁴⁶ ≤ 0`. Check the predecessor. The grid starts at 65536. Radii alternate between 32768 and 8192.
2. Each of 28 blocks uses registered column shifts and rounded Q, K and V projections. The 16 query heads share eight KV heads. Use the registered rotary codes and all causal keys. Choose the first attention shift giving total integer mass at most 4096, then put the remaining mass on the diagonal. Accumulate through the original Q12 output weights, including the −2432 code.
3. For the FFN split Q12 Up and Down codes as `8u + u₁` and `8d + d₁`, with remainders in [−4, 3]. For the two registered SiLU labels `f₅, f₈`, add `d((uh)f₈ + (u₁h)f₅) + d₁((uh)f₅)` across the three blocks of 1024 channels. Multiplication by a label is elementwise. Retain the three exact wide-code corrections in the registration.
4. The tied output projects the last normalized rows times the registered gain and rounds by 2²⁰. Rank all 151936 entries by descending score then ascending ID. The reader checks the top candidates, reconstructs the policy and compares every supplied target.
5. The device transcript `Q3cuda01` binds the expected public statement. Range products, joint lookups, moment checks and matrix reductions lead to three signed Akita openings. The 200 histogram planes, 451 trace planes and 737 model planes are separately padded to powers of two and evaluated with 8, 9 and 10 fresh high coordinates after the claimed vectors are fixed. [DeviceAuthor.lean](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/Akita/DeviceAuthor.lean) covers the conditional projection argument. It does not prove the implementation or the whole Fiat–Shamir protocol.

[Conversion](prepare.py) checks bounds for each integer layer in `bounds.csv`. Q, K and V envelopes stay below 2²¹, Gate and Up below 2³⁴, the FFN products before Down below 2⁵⁴ and the separate attention and FFN contributions below 2⁶¹. The residual execution checks a tighter live bound of |x| < 2⁵⁵. The CUDA author uses split operands on the wide path. These guards can reject a request. Additional limits include bounded corrections and work searches, a 160 MiB advice buffer and a 192 MiB packet cap.

### Vocabulary certificate

The byte after `Q3cuda01` is 2 for the adaptive author. The vocabulary section begins with one byte per target before any leader records. Byte `u` means a step of `8192 * (u + 1)`. The GPU chooses it from the raw score gaps after fixing the exact leaders. The reader derives the short vector and its error from the public final direction. It checks both norm bounds and authenticates the comparison over all rows. Every ambiguous outsider needs an exact raw score. The steps are bound before the first comparison challenge. They have no effect on inference, policy or the registration. Set `Q3_FIXED=1` to emit the earlier route 0 with implicit step 786432.

There is room for 262144 exact comparisons including leaders. Many ties near the cutoff can still exceed it. The device returns no proof on exhaustion. [The synthetic sweep](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0294-readout-grid.md) covers eight histories from 16 to 1024 sources and includes the earlier capacity failure.

## Measurement

On a prepared H100, the timer in [main.cu](device/main.cu) starts with the ID upload and ends after one synchronization when the framed proof and status are in host-visible memory. Inference, all Fiat–Shamir computations, graph work, native openings and serialization run on the GPU. Parsing, tokenization, setup, loading, host file I/O and independent verification are separate. The host submits a fixed sequence of work with no intermediate result-dependent decisions. The CPU prepares the public model registration once.

### Prepared H100 results

[The row coefficient trial](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0303-trace-forms.md) used CUDA 13.2 on an H100 80 GB. The following [wall times](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/bench/akita-opening-chain/results/qwen3-device/run66/replay.csv) are medians on fixed public histories. The response is supplied in full. These times exclude generating the text autoregressively.

| Sources | Targets | Request | Runs | Median ms | Proof bytes | [Check](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/bench/akita-opening-chain/results/qwen3-device/run66/strict.csv) |
|---:|---:|---|---:|---:|---:|---|
| 1024 | 1001 | Fresh greedy response | 3 | 657.88 | 19,481,979 | Passed |
| 1024 | 1001 | Archived response | 3 | 657.24 | 18,566,477 | Failed at index 39 |
| 1024 | 1001 | Last target changed | 2 | 657.58 | 19,481,532 | Failed at index 1000 |
| 244 | 151 | Public top-20 tape | 4 | 245.10 | 5,045,236 | Passed |

The large graph used split counters. [Loading and capture](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/bench/akita-opening-chain/results/qwen3-device/run66/setup.csv) took 4.071 s and 0.100 s, with the model already on the network volume. The replay reserved 28.70 GiB. The [independent reader](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/bench/akita-opening-chain/results/qwen3-device/run66/verified.csv) verified all four evaluations, including the two that failed strict checking. The archived response matches 976 decisions when each prediction is conditioned on its own preceding history. The [fresh response](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0297-strict-response.md) uses the same 24-token prompt with a new once24 rollout.

The default uses [parallel openings](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0292-parallel-openings.md), [integer trace decoding](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0293-integer-trace.md), [fused folds](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0295-fold-carry.md), [pair regeneration](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0296-pair-curve.md), [cyclic parity](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0298-state-parity.md), [in-place trace and moment reductions](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0299-trace-layout.md) and [signed prefixes](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0300-short-roots.md). Set `Q3_SERIAL=1` for serial openings, `Q3_SEPARATE=1` for separate scans and folds or `Q3_KEEP_PAIRS=1` for a stored pair table in the fused path. Use `Q3_DUPLICATE=1` for both earlier reductions, `Q3_MOMENT_PAIRS=1` for the earlier moment reduction alone or `Q3_CANONICAL=1` for full field storage of the three roots.

[Packed integer counts](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/research/observations/O0302-word-histogram.md) use 128 KiB of dynamic shared memory per block. Set `Q3_HALF_HIST=1` for two half-alphabet passes or `Q3_GLOBAL_HIST=1` for the earlier global counters. The latter also removes the large shared memory requirement for this stage. Set `Q3_DIRECT_FORMS=1` to recompute trace factors per channel.

For repeated measurements encode each history once, supply repeated input/output pairs with fresh paths, record `loaded`, `ready`, `replay` and `phase` lines, and verify all complete packets. The [bench worker](https://github.com/ICME-Lab/jolt-atlas/blob/96d163f5c6591d98db0b851061d8cdea36b6635a/bench/akita-opening-chain/research/qwen3-device/h100.py) compares repeated packets by SHA-256. Run `cargo +1.99.1 test --locked --workspace -- --include-ignored` after the host build for the local tests.
