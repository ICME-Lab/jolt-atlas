# Two short sums per internal norm

[I0263](../../../../research/intents/I0263-norm-sums.md) extends the [clamp replay](../clamp-starts/README.md) without an additional polynomial opening. Its three product domains apply separately to every layer and client. The [integer statements](../../../../research/Akita/NormSums.lean) distinguish the bounds for a valid state, valid row labels and a successful projected equality.

## Rows and trace

Store both the input X and the post-attention state M in the signed representation

    x = z + 16384 y
    y = b + 54073 h − 33390077

with |z|≤16255, signed int16 b and 0≤h≤1235. [The encoder](norm.cu) clamps the nearest high part at the two edges. It first checks the old X+O+D residual equation against the actual outgoing state. It then replaces the three digits for the incoming state on planes 143:158 and those for the O increment on 13:28. The projection equation reads M−X for O and the state connection reads M+D for the outgoing value. The final layer needs only the final outgoing position. The field relation determines an integer increment when both adjacent states are bounded as in F1715.

For both rows the prover discloses Y=Σ y² and Δ=Σ(z²+32768zy). The projected checks use the entire feature sum, including all five pieces. The [verifier](norms.py) first tests 0≤Y<2⁵², |Δ|<2⁶², S=2²⁸Y+Δ≥0 and S+53687<2⁷⁸. It then computes the integer square root of S+53687 and the rounded reciprocal using exponent 44 only at the first attention input, otherwise 43. The modular equations are checked together with independent coefficients. F1712 uses equality of Y before lifting Δ. There is no inference from one field residue of S.

Planes 194:224 contain ten triples (w,r₀,r₁). For each of the two inputs in each piece, check

    x Rc = 2³² w + r₀ + 65536 r₁ + 32768

with both remainders signed int16. [The worker](device.py) compares the encoded quotients and reciprocal values with those of the reference before committing. The receiver folds Rc as its own public time vector. The multiplication uses a separate feature and time point, with independent piece coefficients. The coefficients are sampled only after binding the row bytes and the other endpoints. All applications read the same a,m and o as the model reductions.

## Third typed domain

Each scalar in the third table occupies a signed four-column tuple. For each of ten pieces, roles in increasing order test (1,z,0,0), (0,b,0,0), (2,h,0,0), (3,w,clip(w),0), (0,r₀,0,0) and (0,r₁,0,0). The w interval is [−4160,4160]. Four further roles test o=clip(o) for the first four pieces. The fifth uses the existing singleton start row (2,o,0,o) in role 62 of the second tree. Only its last role is the identity. All 64 roles of the third tree are active. Each domain has independent tags and poles. Check the 32 count bits at planes 224:228 by the same descent as [the binary proof](../binary-trace/README.md).

An isolated client receives 48 packets of 21,232 bytes for the third argument and 48·2·1024 ordered records of 16 bytes for the labels. Each record is an unsigned little-endian 64-bit Y followed by a signed little-endian 64-bit Δ. The first 1024 records in each layer are the incoming states. The [CPU reader](reader.py) authenticates these as part of its own local statement. The complete archive separately includes two direct histograms for each of the three domains. Raw model tensors and the other clients' requests are unnecessary to the recipient.

## Memory and evaluation

Use 342 polynomials, 228 ordinary planes and 12 extra readings. The 109-field trace reduction needs 43,889,197,056 bytes before its first fold. Evacuate slot 0 into a temporary half-slot and place groups of 1, 2, 4, 8 and 8 folded slots entirely below their original input range in stream order. The input and output then occupy disjoint halves of the original allocation. Use a 64-bit base offset even for an individual read. The [initial attempt](../../results/norm-sums/pilot/driver.log) crossed a signed 32-bit offset in the first mix.

Use the histogram of the committed counts once per typed table. Threads with the same key in a warp issue one addition. Compare the root pair reconstructed from these counts with the independently built products of all occurrences and the count descent. Release the raw accumulators after their final projection. Preserve the preceding one-opening overlap schedule.

## Reproduce

Use [the toolchain](../live-trace/README.md#build). Set PRIOR to the unpacked, validated clamp-starts worker, WORK to a fresh absolute directory, AKITA to the pinned checkout and LINKER to Zig. Use Clang 19 as clang++ below. The native build emits the trusted schedule for both builds.

```sh
set -eu
here=$PWD
mkdir -p "$WORK/send"
ulimit -s 65520
export RAYON_NUM_THREADS=2 RUST_MIN_STACK=67108864
bash build.sh "$AKITA" "$WORK/local"
python3 -B "$WORK/local/sparse.py" "$WORK/local/pool" "$WORK/local"
ZIG="$LINKER" bash build.sh "$AKITA" "$WORK/linux"
python3 -B kernel.py "$WORK/trace.cu"
clang++ --cuda-device-only -O3 -ffp-contract=off -std=c++17 -x cuda --cuda-gpu-arch=sm_90 \
  -S -nocudalib -nocudainc -Wall -Werror -I. -I../single-root -I../model-opening "$WORK/trace.cu" -o "$WORK/model.ptx"
clang++ -O3 -ffp-contract=off -std=c++17 -x c++ -shared -fPIC -I. -I../single-root -I../model-opening \
  "$WORK/trace.cu" -o "$WORK/host.so"
python3 -B package.py "$PRIOR" "$WORK"
tar xJf "$WORK/bundle.tar" -C "$WORK/send"
sed 's/(143,1024,1024)/(228,1024,1024)/;129,${
s/143/228/g;s/150/235/g;s/151/236/g;s/152/237/g;s/155/240/g;s/215/342/g
}' ../router-ranges/control.py > "$WORK/router-check.py"
root="$PWD/../../results/norm-sums"
(cd "$WORK/send"
 shasum -a 256 -c inputs.sha256
 export PYTHONPATH=.
 python3 -B "$WORK/router-check.py" "$WORK/host.so"
 python3 -B "$here/control.py" "$WORK/host.so")
```

Use the [volume and independent watchdog](../volume/README.md#automatic-idle-detection). The original run used groups of six for dense layers, three for ordinary routed layers and two for the last layer. Both additional occurrence proofs use groups of 12. All 24 slots share the same feature and time challenges. The cost of hashing and registering the embedding is included in the measured online interval.

## Verification

Set OPENING to the CPU model verifier, TARGET to a disposable absolute directory and REQUESTS to the 98,304-byte file built for the [original workload](../maverick-routes/README.md). Use the embedding receipt supplied by the trusted registration. The full archive audit uses all requests and writes separate client files. A recipient must supply its own request independently, even though the command below uses a copy from the fixture.

```sh
set -eu
ulimit -s 65520
export RAYON_NUM_THREADS=3 RUST_MIN_STACK=67108864 PYTHONPATH="$PWD/../early-inputs"
root=../../results/norm-sums
pub="$root/all/h100"
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
pin2=$(cat "$root/embedding-pin.txt")
python3 -B reader.py "$WORK/cpu"
python3 -B "$WORK/cpu/read.py" audit all "$pub" "$pin" "$WORK/local/pool" "$root" "$TARGET" "$pin2" "$REQUESTS"
for s in 0 23; do
  winner=$(python3 -B -c 'import sys,json;print(json.load(open(sys.argv[1]))["tokens"][int(sys.argv[2])])' \
    ../../results/early-inputs/h100/trace.json "$s")
  python3 -B "$WORK/cpu/read.py" client all "$OPENING" "$WORK/local/pool" "$root" \
    ../../results/single-root "$pub/registered.bin" "$pin" "$s" "$TARGET" "$winner" "$pin2" "$TARGET/request-$s.bin"
done
```

The two internal norms and the input bound on O do not establish the causal weights or the source of o. The protocol also discloses the final row, winning router scores and two row sums. The [causal test](../../../../research/intents/I0264-causal-maverick.md) reuses Q10 results for the remaining attention relation. A global soundness analysis is separate.
