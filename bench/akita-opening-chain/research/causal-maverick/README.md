# A hidden causal maximum on the Maverick trace

[I0264](../../../../research/intents/I0264-causal-maverick.md) transfers the Q10 [mirror and scan](../../../../research/Akita/Readback.lean), [exchange of the missing key](../../../../research/Akita/Winner.lean), [six scatter sums](../../../../research/Akita/SelectedKeys.lean) and [slack test](../../../../research/Akita/Quotient.lean). The [new integer lemmas](../../../../research/Akita/CausalMaverick.lean) give the assumptions for the measured integer model. This experiment builds on [the two norm sums](../norm-sums/README.md). There is no Q/K head norm on this model. Read the 48 softmax shifts from the layer records of KL.bin. Each is 7.

## Representation

The [attention table](attention.py) has 99,663 rows before padding with (0,0,0,0) to 2¹⁷. Its byte hash is part of the domain. The first column is the type. The next two columns are the integer value and exponential. The last column is zero.

| Role | Key | Signed source |
|---|---|---|
| 0–19 | (1, D−r, e, 0) | D from a centered score, r from 228–247, e from 248–267 |
| 20–39 | (0, r, e, 0) | Same r and e |
| 40–44 | (0, H mod 32768, 0, 0) | H from V, o and e, high byte from 268–272 |
| 45–49 | (0, J mod 32768, 0, 0) | J from V, o and e, high byte from 273–277 |
| 50–59 | (2, b, 0, 0) | The ten high bytes above |
| 60–63 | Multiplicative identity | No source |

For the shift and rounding in this workload, the exponential vanishes at D=295296. Positive results admit a residual from 0 to 15. Only zero admits all residuals through 32767. The last wide interval is shifted back by 127 so D cannot cross 256·2047². The overlap has a unique output but need not have a unique encoding. The two slacks are H=2N+Z−2Zo and J=2Z−1−H for denominator Z and numerator N. Each is between 0 and 2²³−1. The 4096 contribution of the selected maximum makes Z positive. The high bytes and low residuals jointly prove the quotient. The previous domains still bind the clipped Q,K,V and range of o.

Plane 193 carries each maximum index in ten bits at feature 64·bit+head of its own time. Heads 40 through 63 are zero padded. Planes 278–281 hold binary counts. In the paired planes use time 512·(head mod 2)+r and feature s. For s≤r this is query i=r and key j=s. Otherwise use i=1023−r and j=1023−s. In this second case replace j by i when j is the chosen maximum p. This omits exactly p from that row. KV head floor(h/5) is shared across five queries. The [host controls](control.py) compare sharing ratios two and five and exercise diagonal choices and ties. The [CUDA encoder](attention.cu) reads the actual scores, weights, denominators and accumulators in the inference graph. The reference arithmetic is unchanged.

## Proof order

1. Bind every plane in the layer registration. Compress the four-column table with layer tags and compare occurrence and binary-count products at two independently drawn poles per slot. At the last product step only indices 0 through 27 have both children active.
2. At the resulting occurrence point, form three claims. They are the weighted sum of score gaps, the weighted contribution of the stored pairs to the slacks and the contribution of omitted keys. Bind all three before folding any of them. For role weights α and β on H and J the coefficients are λ=2(α−β) on N−Zo and ρ=α+β on Z. Subtract the public β term once.
3. Reduce the score to a product over 128 channels, 1024 rows and 64 heads. Reduce the value sum over the paired rectangle and heads. The masked scans are inclusive on the lower rows and exclusive on the upper ones. Bind both endpoints of each quadratic reduction before drawing the four coefficients for Q, centered K, the linear bracket on V and o, and the omitted total.
4. Transpose both scans and scatter the corrections to p on a common key and head cube. The cubic check leaves four direct linear reads. Fold the remaining address expression over the query and head cube. Its degree is at most 12 with the ten equality factors and the quadratic term. Include bitness, p≤i and padded zeros. This step leaves two more KV reads and ten bit reads.
5. Bind these endpoints, including the stored exponential read, before the shared trace reduction. All 17 read equations, weight and residual terms, the two virtual slack terms, the integer counts and their Boolean constraints use the same signed trace as the model projections. The [recipient](reader.py) reconstructs its transcript without the other requests. The per-layer attention packet is 21,232 bytes for products and 359 extension elements (5,744 bytes) for virtual claims and reductions.

The vector of 294 evaluation claims uses a separate hash leaf. Hash byte 3, the one-byte slot, the two-byte little-endian count and the ordered extension values. Leaves for smaller messages keep their original tag and single-byte count. Use the same tree paths and bind all slots before drawing the plane coefficients.

## Akita and peak storage

The [signed schedule](../../results/causal-maverick/trace.akita) uses 423 polynomials and two 8192-position blocks per polynomial. The register program checks the six sums of absolute matrix digits against [the uniform certificate](../../../../research/Akita/LowBitOperators.lean). A negacyclic rotation only permutes and changes signs. The bound therefore applies to every allowed signed source. The two-prime reconstruction and the rest of the commitment format stay the same. The [sparse test](../../results/causal-maverick/sparse.log) exercises two queued openings and the new split between position and block coordinates.

There are 282 planes per client and 12 extra readings. The [first mix](package.py) uses four clients at a time, rebuilding each panel from signed source after drawing the first challenge. Resolve the previous opening before loading the next layer. On an expert layer release the 10,737,418,240-byte routed up tensor before sealing. Retain its 3,019,898,880 quantized bytes and decode them on the GPU at each of the two projections. The compressed host traffic is unchanged. Use one client at a time in the original occurrence argument on expert layers and six on the other layers. Use twelve in the three typed arguments. Build the first value messages in six-slot batches. After reducing scores, regenerate each batch of value inputs from the same signed source and its original challenges. This replaces a single 24 GiB allocation and 12 GiB destination with 6 GiB and 3 GiB. The worker sets PYTORCH_ALLOC_CONF to expandable_segments:True. Release the final output matrix before the last trace registration and reload 848,601,600 compressed bytes from host for the matrix proof. The distribution measurements have their own [device counters](../low-bit-operators/profiles.cu).

## Reproduce

Use [the toolchain](../live-trace/README.md#build). Set PRIOR to the unpacked, validated norm-sums worker, WORK to a fresh absolute directory, AKITA to the pinned checkout and LINKER to Zig. Use Clang 19 as clang++ below. The native build emits the trusted schedule for both builds.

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
sed 's/(143,1024,1024)/(282,1024,1024)/;129,${
s/143/282/g;s/150/289/g;s/151/290/g;s/152/291/g;s/155/294/g;s/215/423/g
}' ../router-ranges/control.py > "$WORK/router-check.py"
root="$PWD/../../results/causal-maverick"
(cd "$WORK/send"
 shasum -a 256 -c inputs.sha256
 export PYTHONPATH=.
 python3 -B "$WORK/router-check.py" "$WORK/host.so"
 python3 -B "$here/control.py" "$WORK/host.so")
```

Use the [volume and independent watchdog](../volume/README.md#automatic-idle-detection). All 24 slots share the same final feature and time points. The online interval includes embedding enrollment and all profile probes.

## Verification

Set OPENING to the CPU model verifier, TARGET to a disposable absolute directory and REQUESTS to the 98,304-byte file built for the [original workload](../maverick-routes/README.md). Use the embedding receipt supplied by the trusted registration. The full archive audit uses all requests and writes separate client files. A recipient must supply its own request independently, even though the command below uses a copy from the fixture.

```sh
set -eu
ulimit -s 65520
export RAYON_NUM_THREADS=3 RUST_MIN_STACK=67108864 PYTHONPATH="$PWD/../early-inputs"
root=../../results/causal-maverick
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

The model receipt, embedding receipt, request, schedule and expected output must be independently known to each client. The final residual row, router maxima, norm labels and projected claims are disclosed. No zero-knowledge or global security bound is claimed. Successful verification tests agreement with the chosen integer procedure and trace schedule.
