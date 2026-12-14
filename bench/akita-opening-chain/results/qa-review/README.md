# Auditing the two readers of a shared attention table

[I0148](../../../../research/intents/I0148-existing-qa.md) separates the original FlashProve equations, the old Qwen proof and the new Akita tests. Run from the repository root. Use temporary directories and a copy of Akita at [b2a2506e](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99). The FlashProve repository must contain [the public revision](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c). Export the absolute path to each repository as `akita` and `fp` respectively.

## Original field, original PCS

```sh
b="$PWD/bench/akita-opening-chain"
d="$b/results/qa-review"
r="$b/research"
work=$(mktemp -d)
rev=9e2bdd8ff5bf9c62f18263d7dac189b0400b260c
python3 "$r/qa-readers.py" "$fp" "$work"
cmp "$work/readers.csv" "$d/readers.csv"
cmp "$work/reference.log" "$d/reference.log"
```

[qa-readers.py](../../research/qa-readers.py) uses the [existing observer](../../research/trace-doors.sh) with the public revision's forward oracle map. It requires Git, tar and clang++ with C++17. It builds a temporary verifier with extra reads after row and column construction, then replays the original accepted proof. [reference.log](reference.log) matches the five term counts and four original references in [the earlier log](../native-sources.log). In [readers.csv](readers.csv) i and j are indices of the selected two row coefficients, k and l of the columns. The two triples are the determinants in the original cubic basis. Nonzero triples witness rank two for a nonzero combination of the two readers' outer products on the unrestricted packed rectangle. This measures no Akita opening.

## Reuse of upstream Lean lemmas

Use the pinned Lean toolchain. [UseSites.lean](../../research/UseSites.lean) imports the original scaled-rounding lemma unchanged. The reference and this project have matching dependency pins. The scratch copy below keeps their source trees independent.

```sh
export LEAN_NUM_THREADS=3
(cd research && lake build)
git -C "$fp" archive "$rev" lean | tar xf - -C "$work"
mkdir -p "$work/lean/.lake"
cp -R research/.lake/packages "$work/lean/.lake/"
(cd "$work/lean" && lake build +Inst.Model.All.Addr +Inst.Model.FF.NoWrapNorm)
(
  cd research
  lake env sh -c 'LEAN_PATH="$1/.lake/build/lib/lean:$LEAN_PATH" lean --stdin < "$2"' sh "$work/lean" "$r/UseSites.lean"
  {
    echo 'import Akita'
    echo 'import Inst.Model.All.Addr'
    echo 'import Inst.Model.FF.NoWrapNorm'
    for n in Inst.Model.All.addr_qry Inst.Model.All.addr_key Inst.Model.All.addr_val Inst.Model.All.addr_out Inst.Model.All.addr_x0 Inst.Model.All.addr_head Inst.Model.All.Trace.qry_eq Inst.Model.All.Trace.key_eq Inst.Model.All.Trace.val_eq Inst.Model.All.Trace.out_eq Inst.Model.All.Trace.o_eq Inst.Model.All.Trace.x0_succ Inst.Model.All.Trace.x_head Inst.Model.FFSeg.norm1_at Inst.Model.FFSeg.norm2_at Inst.Model.AttSeg.NW2.maxTo_eq Inst.Model.AttSeg.NW2.sc_link Inst.Model.Site.ssite_sound Akita.Quotient.maximum Akita.Residue.grid
    do
      echo "#print axioms $n"
    done
  } | lake env sh -c 'LEAN_PATH="$1/.lake/build/lib/lean:$LEAN_PATH" lean --stdin' sh "$work/lean" > "$work/axioms.log"
)
cmp "$work/axioms.log" "$d/axioms.log"
```

[The axiom report](axioms.log) covers 18 upstream results and two local ones. The three examples in UseSites check applicability of a lemma given bounds and authenticated membership. No assumption about an Akita verifier is proved by importing these modules.

## Old Q10 proof with the same requests

The old [segment driver](../../src/bin/qwen3-layer.rs) uses the archived patch. Build this copy outside the ONNX project. Use a clean Akita source tree. The panel implementation below uses the unmodified source. Rust 1.99.1 was used for both.

```sh
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864 CARGO_BUILD_JOBS=3
mkdir -p "$work/seg/results" "$work/upstream"
git -C "$akita" archive b2a2506e0f3b4f86321106d253c4a8521c434e99 | tar xf - -C "$work/upstream"
(cd "$work/upstream" && git apply "$b/akita-opening-chain.patch")
cp -R "$b/src" "$b/Cargo.lock" "$work/seg/"
cp "$b/results/qwen3-v16-schedule-1024.akita" "$work/seg/results/"
sed "s|path = \"akita/|path = \"$work/upstream/|" "$b/Cargo.toml" > "$work/seg/Cargo.toml"
(cd "$work/seg" && CARGO_TARGET_DIR="$PWD/target" cargo +1.99.1 build --release --locked --bin qwen3-layer)
exe="$work/seg/target/release/qwen3-layer"
for case in p54 p216
do
  (cd "$d/$case" && "$exe" statement --verify proof)
done
```

The supplied statements pin the public model and endpoint commitments for this test. To reproduce generation, set `ck` to the absolute path of [the Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). Use Python with NumPy. [qa-replay.py](../../research/qa-replay.py) exports exactly P+R−1 positions for each input. It generates and verifies a layer-zero proof for p54 and p216, checks two changed proofs for each and runs sizing alone for p1024. See [layers.csv](layers.csv).

```sh
mkdir "$work/panels" "$work/replay"
tar xf "$b/results/qwen3-fold/panels.tar.xz" -C "$work/panels"
python3 "$r/qa-replay.py" "$exe" "$ck" "$work/panels" "$work/replay"
```

The archive omits the large hints files for p216 and p1024. To reconstruct them, use the [full panel setup](../../research/qwen-fold/README.md) and set `root` to the resulting parent directory. Each of p54 and p216 must contain all four original proof files. [qa-views.py](../../research/qa-views.py) adds output-only recording to temporary copies of both programs. The old program executes the 28-layer checkpoint in trace mode. The other verifies the original full-request proof with host attention. Compare actual little-endian signed 32-bit q, kx, v, o in time, head, channel order at each layer. In the new proof the verifier still reads the raw projections. This is a trace comparison, separate from proving all layers.

```sh
"$r/qwen-fold/build.sh" "$akita" "$work/plain"
python3 "$r/qa-views.py" "$work/seg" "$work/plain" "$ck" "$root" "$work/replay"
cmp "$work/replay/views.csv" "$d/views.csv"
```

To repeat [the clamp audit](ranges.csv), use the nine original cases listed in [the attention measurement guide](../../research/attention/README.md). The [audit](../../research/qa-ranges.py) checks their public lengths before counting each stored KV head once.

```sh
python3 "$r/qa-ranges.py" "$root" "$work/replay"
cmp "$work/replay/ranges.csv" "$d/ranges.csv"
```
