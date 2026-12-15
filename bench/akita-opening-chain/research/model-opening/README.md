# One full model opening at a pinned synthetic registration

[I0233](../../../../research/intents/I0233-model-opening.md) uses a real Akita proof for the [dense diagnostic](../single-root/README.md). The signed source is synthetic and deterministic. The catalog, public height map, generator convention and 256 commitment bytes identify the experiment. The registration pin is a verifier input. The 24 clients also require their own expected local claims. There is no inference trace in these files.

## Replay a single client

Use Akita b2a2506e0f3b4f86321106d253c4a8521c434e99 and the locked bench dependencies with Rust 1.99.1. From this directory set AKITA to the pinned checkout and WORK to a fresh absolute scratch directory. Python 3.12 or later with assertions enabled suffices. Leave ZIG unset for the native build. No GPU or model file is needed.

```sh
export RAYON_NUM_THREADS=3 RUST_MIN_STACK=67108864
ulimit -s 65520
ref=$PWD/../../results/single-root
out=$PWD/../../results/model-opening
pin=b43070582f53beba0bd52321f5fcf17ced4a2d2d35150220681c682b171bda3e
expected=4ca9fd870fe675610ed354615e300130
bash build.sh "$AKITA" "$WORK/local"
python3 -B client.py "$WORK/local/opening" "$ref" "$out/h100/registered.bin" "$pin" 0 23 "$expected" "$out/client.bin"
```

Slot numbers start at zero. The expected claim is a canonical little-endian extension element. This replay can use a directory containing just model.akita and pieces.csv for ref. It reads no peer file. The [archived packet](../../results/model-opening/client.bin) contains the following components in order.

| Bytes | Contents |
|---:|---|
| 16 | Claim compared with the externally supplied value |
| 960 | Three evaluations per quadratic for twenty rounds |
| 15,456 | The other 23 digests for each of 21 exchanges, in slot order |
| 5,968 | Individual evaluations of the 373 model polynomials |
| 78,756 | Complete Akita proof for trial zero |

The client inserts its own digests to reconstruct the point and session. It derives the input terminal from the trial, pin and slot. The Rust checker parses canonical values and uses the ordinary setup check. It also exercises six changes to the point, final polynomial, registered coefficient, session, proof body and proof length. The measured verification intervals exclude initialization, Python and the six negative cases.

To check every slot and recreate the sample, run the following commands. The aggregate input for this producer-side test contains the public synthetic messages for all recipients. Each extracted packet must reconstruct the same statement and proof. The checker repeats the PCS verification once per distinct proof.

```sh
mkdir "$WORK/local-audit"
python3 -B client.py pack "$out/h100" "$WORK/local-audit"
cmp "$WORK/local-audit/clients.csv" "$out/clients.csv"
cmp "$WORK/local-audit/client.bin" "$out/client.bin"
python3 -B verify.py "$WORK/local/opening" "$ref" "$out/h100" "$pin"
```

## Rebuild the device experiment

Use the same compiler as the [dense control](../single-root/README.md) and supply its heights.bin in DENSE. For the recorded arm64 to Linux cross-build set ZIG to the Zig 0.13.0 executable and put LLVM 19 on PATH. On native x86-64 Linux use the ordinary build with ZIG unset.

```sh
clang++ -O3 -std=c++17 -I../single-root arithmetic.cpp -o "$WORK/arithmetic"
"$WORK/arithmetic"
clang++ --cuda-device-only -O3 -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I../single-root inner.cu -o "$WORK/model.ptx"
bash build.sh "$AKITA" "$WORK/cpu"
python3 -B package.py "$WORK" "$DENSE"
```

The package uses the first scan from the recorded dense worker and omits its fixed diagnostic response. Extract bundle.tar into an empty directory on an H100 with NumPy and PyTorch. As a non-root user with a 65,520 KiB stack, run `python3 -Bu h100.py >driver.log 2>&1`. Check the generated registration against the independent pin. Compare both proof digests and use the separate verifier. The recorded run used 22 Rayon threads, 24 clients and two distinct public test instances in one process.

An ordinary Akita CPU backend owns all handles. The external inner operation sends the A prefix to the device worker. Radix-four stages use the [two exact lifts](../../../../research/Akita/ModelOpening.lean) and the [earlier roots](../../../../research/Akita/Inner.lean). The worker sends the inverse residues back through a pipe. The CPU performs reconstruction, eight full coefficient checks and outer compression. The device supplies packed partials after round eight. The native opening later calls the sparse kernel with newly sampled offsets. No full signed model is kept by either process.

The Rust registration interval includes the direct controls. The Python registration interval starts on receipt of the key request. Online time starts before row construction, includes the dense pass, IPC, response, complete CPU proof and receipt of its bytes, and ends before digest and reference checks. The main device buffers are allocated before the online interval. The GPU measure is the PyTorch allocator high water mark. Host measurements include Rust process high water marks and 50 ms cgroup samples. They differ from whole-machine device readings and simultaneous process RSS. See [O0085](../../../../research/observations/O0085-model-opening.md) for the interpretation.
