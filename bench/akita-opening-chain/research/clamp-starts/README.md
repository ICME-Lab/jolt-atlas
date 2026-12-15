# Exact clamped inputs to attention

[I0262](../../../../research/intents/I0262-clamp-starts.md) reuses the [signed gate proof](../gate-intervals/README.md) for the aligned high query, key and value words. There are still two occurrence trees, two table descents per client and one signed-source Akita opening per layer, followed by the registered model opening.

## Public table

[The relation](gate.py) starts with 65,408 signed scalar entries. Use 33,280 ordinary SiLU entries for −16640 ≤ g < 16640 and 212 outer entries. For slope one the base is −16128. Switch to the next slope at 82,048. This gives a gate prefix of 98,900 rows. The new longer plateaus are checked against the pinned table in [the enumeration](validate.py).

Append 7,680 four-wide negative starts, 4,096 singleton starts and 7,648 four-wide positive starts in signed order. Each start row is (2,A,j,c). Here j=0 exactly on the singleton region [−2048,2048), j=1 outside, and c=clip(A) with endpoints ±2047. Append residual rows (3,R,j,0) with R from zero up to 2048·(1+3j) exclusive, first with j=0 then j=1. Append (4,R,j,0) in the same order with upper limit 1+3j. Copy the first legal scalar 2,503 times to complete the table. Bind its little-endian digest and the new registration. Both keys refer to the same signed width word.

Use start roles 48 through 54 and residual roles 55 through 61. The first six pairs reconstruct the high word G=2048A+R. The last pair represents V and gives G=A+R. Only the last two physical right roles are identities. Hence both children are active except in the final two pairs, with interpolated weight 1−p[21]p[22]p[23]p[24]. At the endpoint use all six role bits in physical order and subtract the weighted type constants.

Reuse planes 0 through 11 for six A,j pairs. Plane 12 holds the V start. Plane 178 holds its flag. Planes 179:186 and 186:193 carry the seven clipped values and residuals. The last plane is unused. Of the 206 reads, 194 are ordinary planes. Use one catalog of 291 polynomials for both the signed traces and the embedding. Only the down input buffer is narrowed to 32 bits. A value outside ±134184960 becomes a sentinel that fails the comparison with the exact product. Keep all matrix accumulators wide.

The [compiled checker](clamp.cu) compares the seven reconstructed signed quotients and clipped words against an independent capture of the reference attention routine. The [integer proof](../../../../research/Akita/ClampStarts.lean) uses the explicit bounds on unrotated products and sine and cosine coefficients. Both families need a bounded normalized operand. It establishes agreement with the prescribed rounding conditional on those bounds and the field relation.

## Reproduce

Use [the toolchain](../live-trace/README.md#build). Set PRIOR to the unpacked, validated gate-intervals worker, WORK to a fresh absolute directory, AKITA to the pinned checkout and LINKER to Zig. Use Clang 19 as clang++ below. The native build emits the trusted schedule for both builds.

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
sed 's/(143,1024,1024)/(194,1024,1024)/;129,${
s/143/194/g;s/150/201/g;s/151/202/g;s/152/203/g;s/155/206/g;s/215/291/g
}' ../router-ranges/control.py > "$WORK/router-check.py"
root="$PWD/../../results/clamp-starts"
(cd "$WORK/send"
 shasum -a 256 -c inputs.sha256
 export PYTHONPATH=.
 python3 -B "$here/validate.py" .
 python3 -B "$WORK/router-check.py" "$WORK/host.so"
 python3 -B "$here/control.py" "$WORK/host.so")
```

Use the [volume and independent watchdog](../volume/README.md#automatic-idle-detection). The original run used groups of six for dense layers, four for ordinary routed layers and three for the last layer. The second occurrence proof uses two groups of 12. All 24 slots share the same feature and time challenges. The cost of hashing and registering the embedding is included in the measured online interval.

## Verification

Set OPENING to the CPU model verifier, TARGET to a disposable absolute directory and REQUESTS to the 98,304-byte file built for the [original workload](../maverick-routes/README.md). Use the embedding receipt supplied by the trusted registration. The full archive audit uses all requests and writes separate client files. A recipient must supply its own request independently, even though the command below uses a copy from the fixture.

```sh
set -eu
ulimit -s 65520
export RAYON_NUM_THREADS=3 RUST_MIN_STACK=67108864 PYTHONPATH="$PWD/../early-inputs"
root=../../results/clamp-starts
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

The CPU [reader](reader.py) checks the two product identities, the committed counts, all earlier boundary, decision and model statements and independent client changes. Preserve the original request, setup and two authenticated registration pins. The arbitrary-precision norm, causal score, quotient and residual conditions need independent treatment. The construction makes no privacy or global security claim.
