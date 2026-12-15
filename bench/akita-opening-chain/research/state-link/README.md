# Delayed residual checks and the registered embedding

[I0259](../../../../research/intents/I0259-state-link.md) and [I0260](../../../../research/intents/I0260-embedding-group.md) use one additional signed Akita source for the whole embedding. The 48 trace sources also bind the incoming residual state of each layer. Keep the [router, count and decision controls](../router-ranges/README.md) and the same registered projection proof. The point of delay is to sample the boundary equation only after both neighboring commitments are available.

## What is bound

Each signed source contains 237 polynomials at 24 coordinates. Its 3,976,200,192 coefficients take 7,952,400,384 bytes. The trace uses all 158 planes per slot. Planes 0 through 142 keep the previous layout. Planes 143 through 157 add five state pieces each in three signed base-65,536 limbs. Center both low digits at 32,768. The mid-state and outgoing state use the O and D increments of those same projection proofs. The prover also checks the reconstructed sum directly against the reference at every position. Each client reads only 170 values per layer at the common terminal, with the seven selector and five router reads after the 158 physical planes.

The signed embedding is [packed](state.cu) by vocabulary bucket, feature piece and limb. Of 237 polynomials, 160 hold 16 buckets with 16,384 rows apiece and five pieces of 1,024 features each split into two signed limbs. Raw matrix entries are little-endian signed int32. The low limb is centered even for zero padded rows. The [registration procedure](device.py) reconstructs every matrix entry by a separate path, checks all padding and compares its SHA-256 with the earlier tensor digest before registering. The [embedding pin](../../results/state-link/embedding-pin.txt) is the trusted receipt from this run. Clients must have an authentic pin for this catalog. Self-supplied replacement pins give no guarantee of a particular embedding. The client is also given the earlier model pin, the vector of 24 request digests, its own 4,096 bytes of token IDs and its expected output token. Check the digest vector against the fixed batch digest.

Use the [CPU queue](source.py) to register the embedding and layer 0 before opening the embedding. For boundary i, register layer i before opening layer i−1. Drain the pending response before allocating a third full signed source. Preserve the first source until the last retry. Each adjacent pair fixes a shared point in ten feature and ten time coordinates with five independent piece weights. For each slot the two proofs bind one common scalar in their separate transcript histories. At boundary zero the verifier uses the embedding pin and layer 0 commitment. The 18-round descent aggregates all occurrences of repeated input tokens. The terminal is computed from the client's own IDs and 237 common values. The verifier passes it through the same Akita check as the layers.

For the last boundary send all 5,120 signed 64-bit entries of position 1,023 in little-endian order. Bind them before choosing the final projection and the head weights. [The verifier](state.py) checks the final projection at that fixed time, evaluates the five-limb reference norm with arbitrary precision and checks the projected normalized head input. The final layer also retains the original first-maximum proof. Other clients' requests are unnecessary.

## Reproduce

Use [the toolchain](../live-trace/README.md#build). Set PRIOR to the unpacked, validated router worker, WORK to a fresh absolute directory, AKITA to the pinned checkout and LINKER to Zig. Use Clang 19 as clang++ below. The native build emits the trusted schedule for both builds.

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
sed 's/np.zeros(129,/np.zeros(158,/g' ../live-trace/control.py > "$WORK/host-check.py"
sed 's/(143,1024,1024)/(158,1024,1024)/;129,${
s/143/158/g;s/150/165/g;s/151/166/g;s/152/167/g;s/155/170/g;s/215/237/g
}' ../router-ranges/control.py > "$WORK/router-check.py"
root="$PWD/../../results/state-link"
(cd "$WORK/send"
 shasum -a 256 -c inputs.sha256
 export PYTHONPATH=.
 python3 -B "$WORK/host-check.py" "$WORK/host.so"
 python3 -B "$WORK/router-check.py" "$WORK/host.so"
 python3 -B "$here/control.py" "$WORK/host.so" "$root/requests.sha256")
```

Use the [volume and independent watchdog](../volume/README.md#automatic-idle-detection). The original run used groups of six for dense layers, four for ordinary routed layers and three for the last layer. All 24 slots share the same feature and time challenges. The cost of hashing and registering the embedding is included in the measured online interval.

## Verification

Set OPENING to the CPU model verifier, TARGET to a disposable absolute directory and REQUESTS to the 98,304-byte file built for the [original workload](../maverick-routes/README.md). Use the embedding receipt supplied by the trusted registration. The full archive audit uses all requests and writes separate client files. A recipient must supply its own request independently, even though the command below uses a copy from the fixture.

```sh
set -eu
ulimit -s 65520
export RAYON_NUM_THREADS=3 RUST_MIN_STACK=67108864 PYTHONPATH="$PWD/../early-inputs"
root=../../results/state-link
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

[The state equalities](../../../../research/Akita/StateLink.lean) are field checks. Range and operand conditions on the internal operations are required for an integer interpretation. This experiment does not establish the internal norms, attention, activation gates, a complete soundness bound or privacy. The public last row is a deliberate disclosure.
