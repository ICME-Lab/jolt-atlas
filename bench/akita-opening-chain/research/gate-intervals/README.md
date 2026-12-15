# Wide gates and a second table in the signed trace

[I0261](../../../../research/intents/I0261-gate-intervals.md) extends [the delayed state proof](../state-link/README.md) with two occurrence products and their weighted table products. Keep the original registered model, embedding lookup, expert ordering, selected down projection and last row decision. The same signed-source Akita opening authenticates the new readings.

## Public relation

Use g = gw + 128 on [−4194304,4194304). Use one of 65,236 triples (A,B,s) and a signed t with g = A + B(65536 + t). For −32512 ≤ g < 32512, take A = g, B = 0 and s = Ts[g−128]. On the upper tail use B in {1,2,4,8,16,32,43}. Use the B consecutive starts from −256, except for the last slope which starts at −27264. Set s = 4095. Reflect the whole upper tail by replacing (A,B,s) with (−1−A,−B,0). Multiple valid encodings are harmless. [The Lean checks](../../../../research/Akita/GateIntervals.lean) require both high-clamp plateaus. [Independent enumeration](validate.py) covers the entire domain and validates these assumptions against the pinned implementation.

The first 65,408 rows of [the public table](gate.py) are (0,u,0,0) for −32768 ≤ u < 32640. They serve both t and the up value u. Append (1,A,B,s) for the central keys in ascending order, and then the positive and negative starts per slope. Duplicate the first row 428 times. The digest covers four little-endian signed 32-bit words per row. Equality of the two products uses a fresh linear combination of the four columns fixed after the trace registration, followed by two poles per client. Include the table digest and the registration in this derivation. Multiplicity bits must already be committed. Tuple collisions and product equalities at unlucky poles are separate risks.

Use 16 pieces of 1,024 features at each of 1,024 positions. Put the triple, t, u and the identity in the four successive groups of 16 physical roles. The first 16 pairs have two active children. The next 16 have one. With little-endian role bits the bottom copy correction uses 1−p[24] before the final split. The final role weights use p[20:26] in physical order. The count proof retains the original 32 bits per row with total mass 48·2²⁰. In the trace rounds multiply the independently folded public table, its equality weight and the folded count. This product has degree at most three in one feature or time variable. The verifier evaluates the four public columns at the feature point and seven low time coordinates. The remaining three time coordinates select a count bit within a byte.

The signed sources now use 267 polynomials at 24 slots with 178 planes of 2²⁰ entries per slot. Their 4,479,516,672 signed 16-bit coefficients require 8,959,033,344 bytes. Replace the old gate limbs at 28:60 with A,B pairs. Keep u at 60:76 and s at 106:122. Use 158:174 for t and 174:178 for the new count bits. The other planes are unchanged. Each location uses the same s and u for the selected down product. Keep B and t separate through every fold to check B·t. The 190 reads include seven expert bits and five routed projections. Each client gets 21,232 bytes per layer in addition to the expanded trace. The packet contains the final occurrence claim, the product descent without duplicated roots and the multiplicity proof. Recover both roots from the 64 table subproducts.

The pilot exhausted GPU storage during a routed layer load. Release the large reduction cache before computing the terminal and before the next layer. Load weights before creating new inference scratch. Retain two signed sources until the old opening has drained. At the head store ten bit planes, two linear masks and one common Boolean mask, with ten small coefficients applied in the round kernel. This uses 13 planes instead of 30 in both fold buffers.

## Reproduce

Use [the toolchain](../live-trace/README.md#build). Set PRIOR to the unpacked, validated state-link worker, WORK to a fresh absolute directory, AKITA to the pinned checkout and LINKER to Zig. Use Clang 19 as clang++ below. The native build emits the trusted schedule for both builds.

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
sed 's/(143,1024,1024)/(178,1024,1024)/;129,${
s/143/178/g;s/150/185/g;s/151/186/g;s/152/187/g;s/155/190/g;s/215/267/g
}' ../router-ranges/control.py > "$WORK/router-check.py"
root="$PWD/../../results/gate-intervals"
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
root=../../results/gate-intervals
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

The [reader](reader.py) checks the recipient's packet using its request and the fixed setup. The archive audit also reconstructs two full histograms directly on CPU. The proof of a rounded gate or up value is conditional on the operand bounds and the authenticated linear product. Intermediate normalization and causal attention, general integer lifting, end-to-end security and privacy remain separate questions. The receipt for the embedding is specific to this catalog.
