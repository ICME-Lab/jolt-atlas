# A common model opening with one Maverick inference

[I0247](../../../../research/intents/I0247-row-sum.md) stops the first sumcheck in [the two-pass worker](../shift-opening/README.md) after the seven low row bits. For each of the 1,024 positions, fold the whole pair of public coefficient planes along the row axis. The first plane now factors as α times the original time vector. The second gives a public vector w. At Boolean time t, each rotated Q or K product is a fixed matrix applied to a time-dependent input. Thus w can act on its input. No second evaluation of attention or of the feed-forward network is needed.

[projections.py](projections.py) accumulates the ordinary columns in the first replay. The input side of capture is safe here because all widths are divisible by 256 and only that many threads launch. For a rotary layer both Q and K see the same clamped vector. Keep it once as signed 16-bit words. In a plain layer their coefficient already includes 4,096. [row.cu](row.cu) scales the last 13 families by α, then fills the rotated rows from w. The first 39 families get α in the public combination of routed matrices. Gate and up share their input. [terminal.inc](terminal.inc) checks all 24 final sums before the column stage.

The protocol shares the exact I0246 transcript through draw seven for comparison. Its next hash uses a separate domain. Its Akita session includes α and a digest of the 1,024 coefficients in time order. For 27 rounds and 29 paths the packet has 4 + 27 × 32 + 29 × path length + 373 × 16 bytes plus the proof. The 880-byte trusted input has the same layout as before. These experiments use the captured trace for the expected values. A complete verifier must authenticate those values independently.

## Rebuild and recheck

Use the exact unpacked [I0246 manifest](../../results/shift-opening/h100/inputs.sha256) as PRIOR. Only the listed inputs are used. A changed compiler, binary or source produces a different manifest. The controller must check the original model receipt independently. Use absolute paths for WORK, PRIOR and the CPU OPENING executable. Use the [same volume and guards](../volume/README.md#automatic-idle-detection). Build from this directory with assertions enabled.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I../single-root -I../model-opening row.cu -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC \
  -I../single-root -I../model-opening row.cu -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
(cd "$WORK/send" && shasum -a 256 -c inputs.sha256 && PYTHONPATH=. python3 -B "$here/control.py" "$WORK/host.so")
```

Run h100.py under the [same device conditions](../maverick-products/README.md#recreating-the-worker). To verify archived results locally, use the following commands with TARGET set to an empty scratch directory. The audit and the client checker specialize tracked source only. They do not import code from a result archive.

```sh
set -eu
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=3
ulimit -s 65520
pub=../../results/row-sum/h100
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
python3 -B compare.py
python3 -B verify.py audit "$pub" "$pin" "$TARGET"
for s in 0 23; do
  python3 -B verify.py "$OPENING" ../../results/single-root "$pub/registered.bin" "$pin" \
    "$s" "$TARGET/packet-$s.bin" "$TARGET/expected-$s.bin"
done
```

See [O0095](../../../../research/observations/O0095-row-sum.md) for the counters, timing interval and remaining assumptions.
