# Checking the routed input in every odd layer

[I0258](../../../../research/intents/I0258-router-ranges.md) uses the 17-bit range products and [the prior trace catalog](../last-decision/README.md). The [integer argument](../../../../research/Akita/RouterRanges.lean) assumes the normalized input lies in the symmetric 2,047 interval and the wide router output obeys its projected product and low-word equation. Both parts of the rounded input use the same committed planes as the registered projection proof.

## Layout and order

The prover supplies each client 24 blocks of 1,024 little-endian signed 16-bit winning scores, in increasing odd layer and time order. [The binding](router.py) for that slot and layer precedes both lookup poles. Check the clamped score interval before reading the pinned sigmoid table. The score has to equal the one at the committed seven-bit expert address. The reference applies the high-word clamp before restoring the low three bits, so sorting by the wide output can give a different answer.

[Eleven former padding roles](router.cu) carry the eight router keys packed into one 1,024-row plane, five pieces of the selected input and five of its rounding remainder. Use the same lift as each displaced padding role. In both the denominator and its correction replace the dummy value by the lifted difference between the pole and the new key. The model projection weights are unchanged. The histogram, live mask and both key evaluations use the revised order. This leaves three full padding roles on a routed layer. The 48 layers and 24 slots contain 65,909,293,056 live occurrences.

Within plane 122, rows 128 through 134 still store the expert bits. Rows 256 through 639 now hold the high quotient, clamped quotient and absolute clipping distance in that order. The [terminal](kernel.py) reads them and both wide limbs in rows 0 through 127 at one seven-bit point. Its five extra reads bring the total to 155 values. Their 80 bytes per slot per layer apply to both layer types. One trace now uses 14,468 or 13,316 bytes per slot before the Akita proof. All five additional reads contribute to the same 215-polynomial statement. The [checker](reader.py) retains the head proof and the binary counts.

## Reproduce

Use the [toolchain and network setup](../live-trace/README.md#build). Set PRIOR to the extracted, validated last-decision worker and WORK to a fresh absolute directory. Use Clang 19 as clang++ below. Keep the local verification pool from the [last-decision build](../last-decision/README.md#reproduce) in POOL.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
ulimit -s 65520
export RAYON_NUM_THREADS=2 RUST_MIN_STACK=67108864
python3 -B kernel.py "$WORK/trace.cu"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I. -I../single-root -I../model-opening "$WORK/trace.cu" -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC -I. -I../single-root -I../model-opening \
  "$WORK/trace.cu" -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
sed 's/np.zeros(129,/np.zeros(143,/g' ../live-trace/control.py > "$WORK/send-control.py"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$WORK/send-control.py" "$WORK/host.so")
(cd "$WORK/send" && PYTHONPATH=. python3 -B "$here/control.py" "$WORK/host.so")
```

Launch the worker under the [independent stop and idle monitor](../volume/README.md#automatic-idle-detection). Collect the public results and driver.log. The [first launch](../../results/router-ranges/pilot/driver.log) stopped on a missing Python name before performing a routed check. The saved inputs.sha256 records the corrected package. No data from that pilot enter the reader.

## Local verification

Set OPENING to the CPU model opening verifier and TARGET to a disposable absolute directory. The auditor independently checks all slots. The two isolated recipients take their IDs from the earlier replay. Each needs only its own messages, the supplied model pin and associated public registration and catalogs.

```sh
set -eu
ulimit -s 65520
export RAYON_NUM_THREADS=3 RUST_MIN_STACK=67108864 PYTHONPATH="$PWD/../early-inputs"
root=../../results/router-ranges
pub="$root/all/h100"
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B reader.py "$WORK/cpu"
python3 -B "$WORK/cpu/read.py" audit all "$pub" "$pin" "$POOL" "$root" "$TARGET"
for s in 0 23; do
  winner=$(python3 -B -c 'import sys,json;print(json.load(open(sys.argv[1]))["tokens"][int(sys.argv[2])])' \
    ../../results/early-inputs/h100/trace.json "$s")
  python3 -B "$WORK/cpu/read.py" client all "$OPENING" "$POOL" "$root" \
    ../../results/single-root "$pub/registered.bin" "$pin" "$s" "$TARGET" "$winner"
done
```

The capture compares the selected address, sigmoid scale and all scaled entries directly with the inference. The local audit rechecks the proof, the reported counts and the score extrema. Only the dense count hashes should match the prior control. This conditional check leaves the normalized operands, embedding, state transitions, attention and gated products, a full transcript security argument and privacy open.
