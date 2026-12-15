# Shared attention group for Qwen3-0.6B

[The model contract](../../../../research/intents/I0001-goal.md) fixes deterministic integer inference. This experiment is for the Q10 panel procedure. It uses Akita for the model, digits, residual states and a new group covering the 448 attention heads together. It preserves the Q10 request and the greedy result, including the first stop or the chosen prefix rule. Equivalence to floating-point inference or to the different FlashProve reference model is not implied.

For the smallest packets in these comparisons, [verify a request with a shared Akita opening](#verify-a-request-with-a-shared-akita-opening).

To omit the high corrections, lookup counts, winning keys and Q/K normalization labels, use the standalone build and interval archive below, then [check the committed high words](#check-committed-high-words). [Committed counts](#check-committed-lookup-counts) keeps the high corrections public. [Committed winning keys](#check-committed-winning-keys) keeps the histograms public. [Committed normalization rows](#check-committed-normalization-rows) keeps the positions public for comparison. [The grouped trees](#check-the-grouped-trees) provide the earlier control. [Channel grouping](#measure-channel-grouping-on-verified-packets) is a separate lossless transport experiment.

## Verify public examples without model matrices

Use an unmodified [Akita checkout](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99) at the absolute path `akita`, Rust 1.99.1 and Python 3.11 or newer. Start at the repository root. Use a fresh directory. Leave Python assertions enabled.

```sh
b="$PWD/bench/akita-opening-chain"
here="$b/research/causal"
fold="$b/research/qwen-fold"
work=$(mktemp -d)
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
"$fold/build.sh" "$akita" "$work/plain"
exe="$work/plain/target/release/akita-fold-check"
tar xf "$b/results/interval/public.tar.xz" -C "$work"
python3 "$here/portable.py" "$exe" "$work"
python3 "$here/check.py" "$exe" "$work/causal" "$work/causal" 1
python3 "$here/check.py" "$exe" "$work/interval" "$work/interval" interval
for name in causal interval
do
  cmp "$work/$name/rejections.csv" "$b/results/$name/rejections.csv"
done
```

For the 1,001-token prefix, the direct invocation is

```sh
(cd "$work/interval/p1001/public" && AKITA_PANELS=prefix AKITA_STATE=1 AKITA_QA=interval AKITA_BASIS=shared AKITA_ATTN=host "$exe" verify six request)
```

The archive contains both p54 and p54-jp in each encoding, plus interval versions of wiki00, wiki23 and p1001. The latter has 24 prompt tokens, 1,001 predictions and 1,024 causal input positions. The two WikiText-2 windows each use 1,024 prompt tokens and predict one token. The archive includes the public model constants, registration, catalogs and request. A caller must pin its intended model and statement independently. The checks compare these files with the [saved digests](../../results/interval/portable.csv) and the separate packet digests below. The verifier needs no Metal driver, weight tiles, raw trace or inference runtime.

## Relation and data layout

The [prior-art review](../../../../research/intents/I0148-existing-qa.md) identifies the role of [FlashProve §11.3](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L304-L349). Both the matrix checks and the local attention constraints read a common table. The [S13 comparison](../../results/qa-review/README.md) fixes the Q10 tensor convention independently of its encoding.

- [I0149](../../../../research/intents/I0149-causal-reads.md) derives the transposed read for the two-axis reflection of the causal triangle. [I0150](../../../../research/intents/I0150-shared-attention.md) puts an attained maximum at the omitted entry of each long row, so its contribution has known weight 127. Any tied maximum suffices. Repeated key indices accumulate. Query heads 2h and 2h+1 share K and V at h.
- [qa.rs](../qwen-fold/qa.rs) commits 120 planes of size T × 128 per layer and another T/16 for the quotient table, where T is the padded height. The first 120 are the raw, normalized, high remainder and rotated Q and K planes (24 each), V (8) and rounded attention output (16). Four planes share a polynomial. T of 64, 256 or 1,024 gives 868, 952 or 1,288 polynomials. The largest group represents 675,282,944 signed words or 1,350,565,888 bytes before any copies.
- [The original model reader](../qwen-fold/response.rs) now requests the raw Q,K,V projection at the initial point and both inputs to the output projection after the column rounds. [qa_reads.rs](../qwen-fold/qa_reads.rs) combines these with the energy, rotation, centered-key and lookup checks and ends with one common Akita point. The verifier computes the causal coefficients with linear scans and scatter additions. It does not build the pair table. The prover still computes the pairs.
- [The residual range product](../qwen-fold/residual.rs) also checks virtual scalar remainders and the output rounding slacks. Their terminal read determines the coefficients of a weighted quotient lookup. [The fraction tree](../attention/fraction.inc) checks both the sum and the denominator product. It is shared with [the single-head prototype](../attention/README.md). The scalar counts, quotient counts, correction indices, selected keys and commitments precede the model challenges. The weighted bin sums precede the lookup challenge.
- [I0151](../../../../research/intents/I0151-root-interval.md) uses [root intervals](../qwen-fold/qa_interval.rs) in place of publishing exact Q and K row energies. Its separate domain preserves the matrix commitments and public model. Each label uses three bytes or the 0xffffff marker followed by five bytes. The verifier recovers the exact integer norm multiplier and checks two distances with an additional range tree per block. This does not change the residual norm encoding.

The two new modes are opt-in. Both need `AKITA_STATE=1`. `AKITA_QA=1` selects the raw energies and `AKITA_QA=interval` selects the interval encoding. Omitting both flags restores the original public replay path. All three approaches are non-hiding. In particular the reduced packet still discloses embeddings, selected keys, normalization data, counts and nonzero high corrections. The circuit needs a gap below 2³², two slacks below 2¹⁶ and signed high corrections of magnitude at most 127. It rejects failures of those bounds. They are not proved for every possible Q10 request. At T=1,024, four blocks of seven layers keep each interval scalar product at 242,745,344 factors. The quotient product has 234,881,024. A single fixed-polynomial degree bound is insufficient to establish total security of the noninteractive proof.

## Generate and check the comparison

Prepare the same `root` as in the [residual experiments](../normal/README.md) together with pnext/wiki23. The original public hints are used only for the audit and cross-check. The paired measurements use macOS, Metal, Python with NumPy and the same four Rayon threads. The transport comparison also uses Python Blosc 1.11.4 with Zstd 1.5.6. Keep the working directories separate from any previous measurements.

```sh
AKITA_METAL=1 "$fold/build.sh" "$akita" "$work/metal"
gpu="$work/metal/target/release/akita-fold-check"
qa="$work/qa"
short="$qa/short-label"
mkdir -p "$qa/keys" "$short/keys" "$work/raw" "$work/labels"
(cd "$qa/keys" && AKITA_PANELS=54 "$exe" states six && AKITA_PANELS=54 "$exe" qa-plans six)
cp "$qa"/keys/*.akita "$short/keys/"
python3 "$here/compare.py" "$gpu" "$root" "$qa" "$work/raw"
python3 "$here/audit.py" "$root" "$qa" "$work/raw" p54 p54-jp p216 wiki00 p1024 p1001 pmax
python3 "$here/compare.py" "$gpu" "$root" "$short" "$work/labels" interval p54 p54-jp p216 wiki00 wiki23 p1001 p1024 pmax
python3 "$here/audit.py" "$root" "$short" "$work/labels" interval p54 p54-jp p216 wiki00 wiki23 p1001 p1024 pmax
python3 "$here/transport.py" "$normal" "$qa" "$work/labels"
```

Here `normal` is the directory containing p54-1, p216-1 and the other I0147 public directories. The transport script checks SHA-256 after decompression. It uses [the earlier transport code](../attention/traffic.py) on hints, state and qa separately. It counts the other files at their full lengths. The uncompressed bytes are always what the transcript binds. The transport sizes exclude any application-level framing.

The [raw](../../results/causal/compare.csv) and [interval](../../results/interval/compare.csv) measurements include all ten per-request files. They exclude the request, model constants, registration and catalogs as in [the controls](../../results/normal/compare.csv). The missing residual entry for wiki23 has no paired I0147 run. Each row uses fresh prover and verifier processes. Wall times and peak memory footprints come from macOS `/usr/bin/time -l`. Subphase times overlap the totals. These are single M3 Pro observations, with CPU attention proof generation and a partially Metal-accelerated model prover. They cannot establish a CUDA speedup.

The independent NumPy checks enumerate full causal rows from the older raw hints. See [raw](../../results/causal/audit.csv) and [interval](../../results/interval/audit.csv) comparisons. Counts include dummy slots. The S13 hashes are available for p54 and p216 only. The matrix dot product check on raw hints complements the weight-free [portable verification](../../results/interval/portable.csv). Mutated-packet tests are listed for [raw](../../results/causal/rejections.csv) and [interval](../../results/interval/rejections.csv). Successful tests establish behavior on these inputs. They do not supply an extraction proof.

## Check the algebra with fresh messages

A separate test uses the original p54 residual hints from [the earlier archive](../../results/normal/public.tar.xz). It generates the range and lookup reductions again under a separate challenge input for each case. The [six inconsistent cases](../../results/interval/relations.log) exercise both model reads, a key change within the causal range, swapping two unequal slacks with the same histogram and moving one quotient count. It tests the reductions alone. The packet tests above cover the openings and the full verifier. Run this test by itself because the panel choice is process-wide.

```sh
mkdir "$work/earlier"
tar xf "$b/results/normal/public.tar.xz" -C "$work/earlier"
cp "$work/interval/p54/public/qa-15.akita" "$work/earlier/p54/"
(cd "$work/plain" && cargo +1.99.1 test --locked --bin akita-fold-check --no-run)
testbin=$(find "$work/plain/target/debug/deps" -type f -name 'akita_fold_check-*' -perm -111 | head -1)
(cd "$work/earlier/p54" && AKITA_STATE=1 AKITA_QA=0 AKITA_PANELS=54 AKITA_BASIS=shared "$testbin" --ignored inconsistent_reads --nocapture)
```

## Repeat an endpoint or storage comparison

Use the same Q10 inputs, executable build options and old interval work directory `short`, including its keys and per-case logs. The [I0152 test](../../../../research/intents/I0152-tree-endpoints.md) uses the earlier interval build at revision b620a3e7f as the control. To compare a later implementation set the last directory argument to the corresponding earlier work directory. Give each new run a fresh working and results directory.

```sh
python3 "$here/repeat.py" "$gpu" "$root" "$work/new" "$work/result" "$short" p54 p216 wiki00 p1001
```

The [paired table](../../results/endpoints/paired.csv) measures process time, peak footprint and prover phases. It uses the same inputs and four Rayon workers as the original runs. The [full record](../../results/endpoints/compare.csv) contains the packet digests and the independent verification results. The script requires equality of the entire public directory as well as equality of the proof digests with the stored interval results. Timings compare isolated runs across versions, without randomization. Interpret short-run fluctuations cautiously.

For [shared words](../../../../research/intents/I0153-shared-words.md) start with the interval work from revision 81fce6d4b as `previous`. Use the same plans and public inputs. The retained path comes first, then the direct path in reverse request order.

```sh
AKITA_HOLD=full python3 "$here/repeat.py" "$gpu" "$root" "$work/full" "$work/full-data" "$previous" p54 p216 wiki00 p1001
AKITA_HOLD=stock python3 "$here/repeat.py" "$gpu" "$root" "$work/direct" "$work/direct-data" "$work/full" p1001 wiki00 p216 p54
(cd "$work/plain" && cargo +1.99.1 test --locked --bin akita-fold-check signed_slices_match_owned)
```

The [first comparison](../../results/shared-qa/full/paired.csv) changes the ownership of signed words. The [second](../../results/shared-qa/direct/paired.csv) keeps shared words and disables retained projections. The two comparisons test the same public files. They measure the process footprint with all other allocations still present.

## Weighted tree rounds

Use the [standalone proof](../../../../research/Akita/WeightedRound.lean) and [external adapter](../UseRounds.lean) to check the equality functional. Follow [the reference setup](../../results/qa-review/README.md) with the exact revision 9e2bdd8ff5bf9c62f18263d7dac189b0400b260c. Set `ref` to the absolute path of its extracted Lean project. In particular, the original Alg.SumCheck source is unchanged.

```sh
(cd "$ref" && lake build +Alg.SumCheck)
(
  cd research
  lake build
  lake env sh -c 'LEAN_PATH="$1/.lake/build/lib/lean:$LEAN_PATH" lean --stdin < "$2"' sh "$ref" "$here/../UseRounds.lean"
)
```

See the [axiom output](../../results/weighted/axioms.log). The new tree mode is explicit. The three existing catalogs and Akita openings apply. Separate transcript domains bind the protocol version before any read. Check a [three-request archive](../../results/weighted/delta.tar.xz) using only the interval examples already extracted above. Start from a fresh copy so the original control remains available.

```sh
mkdir "$work/weighted"
for name in p54 p54-jp p1001
do
  cp -R "$work/interval/$name" "$work/weighted/"
done
tar xf "$b/results/weighted/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/weighted" weighted
python3 "$here/check.py" "$exe" "$work/weighted" "$work/weighted" weighted
cmp "$work/weighted/rejections.csv" "$b/results/weighted/rejections.csv"
```

The [full-request checks](../../results/weighted/portable.csv) used a verifier built without Metal. To regenerate from the original prover directory `qa` and the model inputs `root`, keep the earlier interval outputs in `$qa/short-label`. Use fresh output paths.

```sh
mkdir "$qa/weighted"
cp -R "$qa/keys" "$qa/weighted/"
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/weighted" "$work/tree-data" weighted p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
python3 "$here/trees.py" "$work/tree-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/tree-data" weighted export
```

[trees.py](trees.py) predicts the savings from the number of variables of each product and fraction tree. For the [transport comparison](../../results/weighted/trees.csv) it checks the hashes of all three compressed files before using the earlier frame lengths. The other files count in full. Each case includes all ten packet files and excludes the fixed public inputs. The standard verifier checks the uncompressed files. Separate tests exercise the new endpoint encoding at coordinates zero and one and compare the old cubic evaluations with a dense reference. The [earlier isolated test](#check-the-algebra-with-fresh-messages) also selects the new messages when run with `AKITA_TEST_WEIGHTED=1`.

## Check the linked input projection

In [I0155](../../../../research/intents/I0155-embedding-link.md) the caller still provides the token request and pinned catalogs. With `AKITA_QA=linked` the verifier receives only the winner scores in the hints file. The row-first reduction carries a new 16-byte evaluation before the initial challenge, also bound to the first committed residual. The representative cover still requires individual input rows. Use weighted mode for that control.

The following uses the interval files extracted above. [changes.py](changes.py) checks the uncompressed packet lengths, the hashes of each file, the exact score suffix of the public-embedding control and the verifier output. The [four-case archive](../../results/linked/delta.tar.xz) only replaces changed files. Leave the original examples in place.

```sh
mkdir "$work/linked"
for name in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$name" "$work/linked/"
done
tar xf "$b/results/linked/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/linked" linked
python3 "$here/check.py" "$exe" "$work/linked" "$work/linked" linked
cmp "$work/linked/rejections.csv" "$b/results/linked/rejections.csv"
```

For fresh [input consistency tests](../../results/linked/relations.log) use the full original raw p54 hints from the prover input directory. The residual-only archive above omits the intermediate residual rows this test needs.

```sh
mkdir "$work/input"
cp "$root/p54/request" "$root/p54/model" "$root/p54/hints" "$qa/keys/state-16.akita" "$qa/keys/qa-15.akita" "$work/input/"
(cd "$work/input" && AKITA_STATE=1 AKITA_QA=linked AKITA_PANELS=54 AKITA_BASIS=shared "$testbin" --ignored input_binding --nocapture)
```

To regenerate [the comparison](../../results/linked/projection.csv), use the same original model inputs and Python with NumPy and python-blosc. The reference sizes come from the weighted run. The lossless transport accounting reuses the earlier state and attention frame lengths only after comparing hashes. It recompresses and restores the new score file. The verifier sees the original bytes in all modes.

```sh
mkdir "$qa/linked"
cp -R "$qa/keys" "$qa/linked/"
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/linked" "$work/link-data" linked p54 p54-jp p216 wiki00 p1001 wiki23 p1024
python3 "$here/projection.py" "$qa/linked" "$work/link-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/link-data" linked export
```

## Check the grouped trees

[I0156](../../../../research/intents/I0156-paired-trees.md) uses `AKITA_QA=grouped` with the same catalogs and all existing Akita readers. It links the input as in I0155 except for the representative cover, which still needs the original public rows. Four residual stages occupy one scalar domain. The last eight output words per channel group share a reduction across layers within each histogram. At height 1,024, one range slice and the gap remainders alternate, giving distinct reads from the last two children. The fraction trees of layer pairs do the same at every supported height. Separate coefficients bind both coordinates for each layer. No coupling is inferred from the root alone.

Use the [interval examples](../../results/interval/public.tar.xz) extracted above, plus [the grouped delta](../../results/grouped/delta.tar.xz) directly. Earlier deltas are optional and do not stack.

```sh
mkdir "$work/grouped"
for name in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$name" "$work/grouped/"
done
tar xf "$b/results/grouped/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/grouped" grouped
python3 "$here/check.py" "$exe" "$work/grouped" "$work/grouped" grouped
cmp "$work/grouped/rejections.csv" "$b/results/grouped/rejections.csv"
```

[The packet checks](../../results/grouped/rejections.csv) include eight p1001 swaps preserving the last sibling product or fraction merge. This changes the rest of the transcript. For fresh messages use the p54 input test above with `AKITA_QA=grouped`, then the earlier `inconsistent_reads` command with both `AKITA_QA=0` and `AKITA_TEST_GROUPED=1`. [Isolated tests](../../results/grouped/tests.log) check both terminal children directly, including an independent dense projection. [The formula comparison](../../results/grouped/grouped.csv) counts tree savings and the size changes of all three openings. The [portable results](../../results/grouped/portable.csv) cover all eight requests.

```sh
mkdir "$qa/grouped"
cp -R "$qa/keys" "$qa/grouped/"
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/grouped" "$work/group-data" grouped p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
python3 "$here/grouped.py" "$work/group-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/group-data" grouped export
```

## Measure channel grouping on verified packets

[I0157](../../../../research/intents/I0157-channel-defaults.md) changes only how a verified side file can be stored or transferred. [channels.rs](channels.rs) is a fixture reader with assertions. The standalone verifier always uses the restored original bytes. The experiment also computes the corresponding algebraic projections in the Akita quadratic extension using two deterministic sets of weights, one zero on half the time rows. These are arithmetic checks separate from the proof transcript.

The following uses the clean Rust build from the first section and the four grouped examples. Use a Python environment with NumPy and python-blosc. For all eight examples replace the second argument of channels.py with `"$qa/grouped"` from the previous section and omit the four names.

```sh
deps="$work/plain/target/release/deps"
rustc +1.99.1 --edition 2021 -O -D warnings -L "dependency=$deps" \
  --extern "jolt_field=$(ls "$deps"/libjolt_field-*.rlib)" \
  --extern "akita_config=$(ls "$deps"/libakita_config-*.rlib)" \
  "$here/channels.rs" -o "$work/channels"
python3 "$here/channels.py" "$work/channels" "$work/grouped" "$work/channel-data" p54 p54-jp wiki00 p1001
```

[The full-packet comparison](../../results/channels/transport.csv) reports the sum of all ten files before and after the same shuffle codec. Only hints, state and qa are compressed. The [per-stream counters](../../results/channels/planes.csv) include encoding, restoration and both sets of probes in nanoseconds. Probe construction and file I/O are excluded. Each nominal projection multiplies once per active channel, once per exception class and once per nonzero default for a known total row weight. It still sums the weights at every exceptional position. The control multiplies twice per nonzero entry. The counts do not price different field operand widths or guarantee an end-to-end gain.

Each high list begins with a little-endian 16-bit count of active channels. Each channel carries a 16-bit index, a default byte and a one-byte number of other values. An upper word h is represented by h+128. For each exception value send its byte and a 16-bit count n, then n sorted 16-bit row indices if 2n ≤ T/8, or a T-bit mask otherwise. Bit zero is the first row in each byte. Omitted channels are all zero. The majority variant explicitly lists zeros that supersede a nonzero default. All original channel indices and values are recovered before hashing.

## Repeat the projected key fold

The current grouped prover applies [I0158](../../../../research/intents/I0158-key-fold.md). Keep the grouped verifier and the [public examples](#check-the-grouped-trees). To reproduce the before/after comparison from the repository root, use the unmodified Akita source and full prover inputs from above. Generate the reference in a fresh directory from the original grouped code. Use `gpu` for the current Metal build. Only the original executable needs the older tree.

```sh
mkdir "$work/prior"
git archive 1c0a8dc67:bench/akita-opening-chain Cargo.toml Cargo.lock src/segment/sumcheck.rs \
  research/qwen-fold research/attention/endpoints.inc research/attention/fraction.inc | tar xf - -C "$work/prior"
old="$work/prior/research/qwen-fold"
AKITA_METAL=1 "$old/build.sh" "$akita" "$work/old-metal"
before="$work/old-metal/target/release/akita-fold-check"
mkdir "$work/before" "$work/after"
cp -R "$qa/keys" "$work/before/"
set -- p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
AKITA_HOLD=full python3 "$here/compare.py" "$before" "$root" "$work/before" "$work/before-data" grouped "$@"
AKITA_HOLD=full python3 "$here/repeat.py" "$gpu" "$root" "$work/after" "$work/after-data" "$work/before" grouped "$@"
python3 "$here/key-cost.py" "$work/after" "$work/cost.csv"
cmp "$work/cost.csv" "$b/results/pushed/cost.csv"
```

[repeat.py](repeat.py) matches the actual bytes of all 16 files including the ten packet files, the request and all pinned material. It also checks lengths and hashes from [the earlier measurements](../../results/grouped/compare.csv). To reproduce the operation counts for just the four archived requests, use the following after [extracting the grouped examples](#check-the-grouped-trees). This needs neither a GPU nor the weights.

```sh
python3 "$here/key-cost.py" "$work/grouped" "$work/four.csv" p54 p54-jp wiki00 p1001
grep -E '^(case|p54|p54-jp|wiki00|p1001),' "$b/results/pushed/cost.csv" > "$work/expected.csv"
cmp "$work/expected.csv" "$work/four.csv"
```

### Accounting for both passes

[The counter](key-cost.py) reads only pinned files with short normalization labels. For padded height T let m=T/2. One of the 14 layer pairs has 16m rows and m key pairs per row. A query boundary and at most two moved maxima need individual treatment. The columns `rows_0` through `rows_3` give the distribution over all layer pairs. All counts include padding.

- In [the endpoint reduction](../../../../research/intents/I0154-weighted-rounds.md) the leading term determines the remaining message once both endpoints are given. In the I0156 implementation, the two passes together used 8 numerator multiplications, 3 for the projected product, 1 for the inner equality factor and 4 for interpolation per pair of columns across the two layers. Add the generation of the inner and outer equality weights and one outer multiplication for each block's leading term. Exclude the endpoint and prefix bookkeeping in both versions.
- [The new prover](../qwen-fold/qa_pairs.inc) uses 2 extension products per regular pair for the two folded numerators. The denominators use 4 base products. The coefficient uses 6 wide signed products and one product of short differences. A fallback uses 17 extension products because merging the two fractions and then projecting takes 4 products instead of 3. On every row include 7 extension products for both orientations and the final weight, plus 12 signed coordinate reductions. Each layer pair builds two tables of 16T extension products, at different times. Its equality vectors cost (m−1)+(16m−1) products.
- `word_read_B` counts only the four signed 16-bit quotients on each pass. `projection_B` counts a single table. `leading_tables_B` includes that table, both equality vectors and the packed key weights. It excludes capacity slack, stack space and the output. Both provers still produce the same first folded table, and the projected implementation initializes its output to zero. These are expression counts and logical array lengths. They do not model cache misses, compiler optimizations or relative cycle costs.

See [the corresponding Lean properties](../../../../research/Akita/KeyFold.lean), [full runs](../../results/pushed/compare.csv), [matching files and phase times](../../results/pushed/paired.csv) and [the cost breakdown](../../results/pushed/cost.csv).

## Repeat the two quotient reads

[I0159](../../../../research/intents/I0159-quotient-reads.md) changes how the grouped prover computes the channel and time sumcheck. The signed quotient planes have two linear readers per layer. The prover now folds their projections. At the common point it evaluates each original signed plane separately to recover the required ordered Akita claims. The other forms, wire format, reader challenges, opening and verifier remain the same.

Start from the original model inputs and generated catalogs above. Use the [two-build procedure](#repeat-the-projected-key-fold) with revision `1433b0c2c` as the reference. Use fresh directories for both builds and their outputs. The additional counts and clocks come from the current executable.

```sh
python3 "$here/planes.py" "$work/after" "$work/after-data"
```

[The counters](../../results/planes/reads.csv) assume T/16 planes, 128T coefficients per plane and 28 layers. Each table visits 128T−1 pairs through all coordinates. The previous prover scanned the short quotient source for the first three messages and the first stored fold at T=1,024. At smaller heights it used one message and one fold. Both projected paths now scan once for the contractions and once for the individual evaluations. The raw byte counts cover only the signed quotient words. The table volumes count 16 bytes per extension element at the first materialization. `late_weights_B` counts the final common equality vector. Tile accumulators for 256 adjacent cells take 16 KiB per worker. Temporary vectors, allocator capacity and the original short words still matter for process peak.

The `project_ns` and `revisit_ns` columns are inside `new_reads_ns`. The remainder covers all other work in that clock, including model read preparation, the folding of every active plane and the final checks. [The full comparison](../../results/planes/paired.csv) comes from the same 16-file test as the projected key fold. [O0023](../../../../research/observations/O0023-quotient-reads.md) discusses the first two long requests.

## Repeat the early channel contraction

The linear planes now use the [time and head projections](../qwen-fold/qa_channels.inc) before the first seven challenges. The points, interleaved with the same messages from other planes, are unchanged. The prover restores a time vector for each original linear plane immediately after the seventh challenge. It retains the separate quadratic terms on the raw input. See [the algebra and bounds](../../../../research/Akita/ChannelCut.lean), [the request-level observations](../../../../research/observations/O0024-channel-cut.md) and [the tests](../../results/channel-cut/tests.log). The channel test compares all message elements against the original computation for signed extremes, corrections, unequal numbers of separable terms, a rotary table with both axes and challenges including 0 and 1.

Use the [two-build procedure](#repeat-the-projected-key-fold) with revision `d8dc8c955` as the reference and the channel implementation as the new build. The same full-height examples and the two padded layouts have identical catalogs. Use a new directory for each run.

```sh
python3 "$here/channel-cut.py" "$work/after" "$work/after-data"
```

[The resulting table](../../results/channel-cut/reads.csv) counts adjacent channel pairs, summed over all seven rounds for the 96 affected planes per layer. It includes the shared rotary contraction. The new signed coordinate product count includes each time contraction, head contraction and the second read after seven rounds. The old byte count uses the first stored fold after three challenges for T=1,024 and one at the two smaller heights. The new sizes give projected vectors and restored time rows at their respective logical lengths. Temporary buffers, coefficient storage, allocated capacity and the still-live words are excluded. Both new times are contained in the inclusive read. The other work includes the two quotient passes in I0159.

When `AKITA_PHASES` is set on macOS Metal, the bridge samples the current and lifetime physical footprint using [XNU rusage_info_v4](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/resource.h). [The boundary report](../../results/channel-cut/footprint.csv) keeps all high-water increases and selected milestones. The previous column is the actual preceding sample, even when that sample is omitted from the file. A change places the last increase between samples. The current footprint at the end of the interval may already be smaller. Compare the final sampled high with the peak from `/usr/bin/time -l` via `exit_minus_profile_B`. These measurements cover a single process on unified memory.

## Repeat the single residual source

Before the first model proof the prover commits to three signed 16-bit planes for each of the 57 residual stages. [I0161](../../../../research/intents/I0161-state-words.md) lets the application read the same allocation through the [signed source used for attention](../qwen-fold/qa_source.rs). [StateWords](../../../../research/Akita/StateWords.lean) separates the four low range reads, corrected pair and energy calculation, sparse terminal correction and size counts. The prover merges high corrections with the original low words in order. The public cover and both kinds of input projection keep their original values. See the [test results](../../results/state-words/tests.log).

Use the [two-build procedure](#repeat-the-projected-key-fold) with revision `ad1dc3b72` as the reference, the single-source revision for the new build and `AKITA_HOLD=full` on both.

```sh
python3 "$here/state-words.py" "$work/before" "$work/after" "$work/after-data"
```

[The comparison](../../results/state-words/storage.csv) counts 57·3·1,024·T coefficients. Before this change each cost six bytes across both allocations, then two bytes. Both versions also have high corrections, gains, scales, folded tables, setup and other live data. The state preparation sample follows generation of all stages. The inputs sample follows construction of the ordered sources, immediately before commitment. The opening sample follows the first joint opening for weights and digits. The forms sample follows the state reduction. The first two columns after the logical storage identify the intervals of the last increases, as in the channel experiment. All the per-phase footprint fields are live bytes at the recorded boundary. The process peak may be larger.

[Replay](../../results/state-words/replay.log) uses the prior standalone verifier without Metal or weights. [The phase comparison](../../results/state-words/paired.csv) also checks every public artifact against the earlier run and the grouped archive hashes.

## Repeat the three-round energy window

[The first three quadratic messages](../../../../research/intents/I0162-energy-window.md) now use 8 by 8 matrices over the same field and restore the ordinary per-row tables after those challenges. [The Lean results](../../../../research/Akita/EnergyWindow.lean) include signed accumulator limits. The [tests](../../results/energy-window/tests.log) exercise the signed extrema together with the previous dense equations.

Use the [two-build procedure](#repeat-the-projected-key-fold) with revision `311f055c0` as the reference, the three-round implementation for the new build and `AKITA_HOLD=full` on both.

```sh
python3 "$here/windows.py" "$work/after" "$work/after-data"
```

[The table](../../results/energy-window/windows.csv) counts the 36 unique scalar products per block of eight and two weighted coordinates per coefficient, row and energy plane. This excludes the separate linear terms, contractions of the small matrices, restoration and later rounds. The logical byte counts cover the first live table of quadratic planes, excluding capacity, original inputs and linear terms outside the residual triple. At T=1,024 the old Q/K implementation already used three raw rounds. At T=64 and 256 it stored the result of one. `state_window_ns` and `state_reload_ns` are inside `new_forms_ns`. `qa_window_ns` and `qa_third_ns` are inside `new_reads_ns`. The third-round time includes other bindings in the same loop. Never add these subclocks to the inclusive clocks. The [phase comparison](../../results/energy-window/paired.csv) checks identical public files. [Independent replay](../../results/energy-window/replay.log) uses the earlier standalone verifier without model weights or Metal.

## Capture the exact attention records during prefill

The [grouped proof on Metal](../../../../research/intents/I0163-prefill-witness.md) records the first index attaining each maximum, the packed 32-bit gaps and both 16-bit rounding witnesses in [the attention kernel](../qwen-fold/attention.metal). The [host](../qwen-fold/qa.rs) consumes the rounded results in the model and emits the same short planes, corrections, counts and side data as the separate host replay. It skips the private QKV bridge. Raw trace dumps and the other formats still use the original replay path. All commitments and queries remain in their original order.

Use the [two-build procedure](#repeat-the-projected-key-fold) with revision `82edd872d` as the reference and full retention in both builds. The new case directories must be fresh. To isolate the contribution and reproduce the retained projection check, run

```sh
python3 "$here/forward.py" "$work/before" "$work/after" "$work/after-data"
mkdir "$work/check"
AKITA_HOLD=check python3 "$here/repeat.py" "$gpu" "$root" "$work/check" "$work/check-data" "$work/after" grouped p54-jp p216 p1001 pmax
```

[The comparison](../../results/prefill-witness/forward.csv) gives the number of score cells and scalar multiplications in one pass. The reference computes these once during tracing and again during witness preparation. The new path eliminates the second pass. `qkv_bridge_B` is the difference between the sizes at the state and attention boundaries. `captured_hint_B` includes the remaining private embeddings, O, down and prediction fields just after the forward pass. The new per-layer return size counts the gap rectangle including padding, two slacks per real channel and one index per real query. Host storage and device storage can coexist at the copy. The output consumed by the model is common to both versions.

`recorded_ns` includes normalization, rotation, dispatch and recording the original inputs and outputs inside the trace. The old `prepare_ns` includes host recomputation inside binding. Compare `trace_bind_ns` and the full process to charge both phases. The digit commitment and other stages still count in the process totals. The [phase and hash checks](../../results/prefill-witness/compare.csv), [file comparison](../../results/prefill-witness/paired.csv) and [old and new packet replay](../../results/prefill-witness/replay.log) use the same public verifier interface.

[The Metal tests](../../results/prefill-witness/metal.log) require a device. The check below uses the bridge already compiled by `build.sh`. The [ordinary tests](../../results/prefill-witness/tests.log) use the plain build.

```sh
(cd "$work/metal" &&
  CARGO_TARGET_DIR="$PWD/target" cargo +1.99.1 rustc --profile test --bin akita-fold-check --features metal --locked --jobs 3 --message-format=json -- \
    -L "native=$PWD" -l static=resident -l framework=Foundation -l framework=Metal -l dylib=c++ -l dylib=objc > test.json &&
  binary=$(python3 -c 'import json
xs = [r["executable"] for r in map(json.loads, open("test.json")) if r.get("executable") and r["profile"]["test"] and r["target"]["name"]=="akita-fold-check"]
assert len(xs) == 1
print(xs[0])') &&
  AKITA_TEST_DEVICE=1 "$binary" --test-threads 1)
```

The active GPU tests check real and padded rows, mirrored writes, the exact maximum representable gap, rejection beyond the gap and slack bounds, tied maxima and the wide integer fallback. [PrefillWitness](../../../../research/Akita/PrefillWitness.lean) covers the corresponding algebra. It does not formalize the Metal execution model.

## Repeat the delayed range shifts

Follow the [projected key fold comparison](#repeat-the-projected-key-fold) with revision `b92c1f8dc` as the reference, `grouped` and `AKITA_HOLD=full` in both builds. Keep all eight cases. After `repeat.py`, run

```sh
python3 "$here/leaves.py" "$work/after" "$work/after-data"
```

[The leaf totals](../../results/product-leaves/leaves.csv) count one tree per logged bottom reduction, including the two virtual interval distances. Each block of eight consecutive unsigned words contributes nine signed statistics to the suffix reduction. The first two messages use these statistics and the endpoints inherited from the previous layer. A second pass computes the quarter-size extension table from both challenges. [ProductLeaves](../../../../research/Akita/ProductLeaves.lean) gives the identities. The grid and restore clocks are contained in the combined state-tree and attention-range clocks. Internal layers of the product trees and the separate fraction proofs still run. The avoided writes column counts the extension entries of a first fold over all trees. It excludes reads, temporary sums, allocator behavior and physical traffic.

[The paired comparison](../../results/product-leaves/paired.csv) checks all 16 files. The [plain verifier replay](../../results/product-leaves/replay.log) uses the same packet archive as the grouped reference. The [ordinary tests](../../results/product-leaves/tests.log) compare the restored table and transcript to a direct calculation.

## Check committed normalization rows

Start from the [plain build and interval examples](#verify-public-examples-without-model-matrices). The [rows overlay](../../results/norm-rows/delta.tar.xz) applies directly to the interval files. It replaces the 171-polynomial state catalog with the 179-polynomial catalog. The model, registration, model plan and attention plan are identical.

```sh
mkdir "$work/rows"
for name in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$name" "$work/rows/"
done
tar xf "$b/results/norm-rows/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/norm-rows" rows
python3 "$here/check.py" "$exe" "$work/rows" "$work/rows" rows
cmp "$work/rows/rejections.csv" "$b/results/norm-rows/rejections.csv"
```

The [integer certificate](../../../../research/intents/I0165-norm-rows.md) commits eight unsigned words per row as centered coefficients. The state commitment covers all 28 layers and 24 heads per layer before the challenges. Attention checks four further expressions as virtual range leaves. Its reduction returns three claims to the state reduction. These cover the eight words, the remaining part of the four expressions and the scale factors for the raw input reads. The scale terms keep two time vectors per layer because the original leaves straddle the boundary at 128. The state proof absorbs the attention reduction and draws fresh mixing scalars. No new group or new application opening point is needed.

[The rejection data](../../results/norm-rows/rejections.csv) cover all eight new planes, the energy split and both additional tree terminals. [The independent reductions](../../results/norm-rows/relations.log) regenerate challenges and messages with a false projection, exchanged low distances and exchanged root limbs. Run this check in a directory containing the p54 private replay inputs `request`, `model`, `hints`, plus the state and attention catalogs for this height. In the ordinary test executable from the plain build use

```sh
AKITA_STATE=1 AKITA_QA=rows AKITA_PANELS=54 AKITA_BASIS=shared "$testbin" --ignored row_coupling --nocapture --test-threads 1
```

To regenerate all eight requests after [the original proof inputs](#generate-and-check-the-comparison) and the grouped control are available, use a new directory. Keep the unmodified QA catalogs and use the same runtime parameters as the control.

```sh
mkdir -p "$qa/rows/keys" "$work/rows-data"
cp "$qa/keys"/qa-*.akita "$qa/rows/keys/"
(cd "$qa/rows/keys" && AKITA_QA=rows AKITA_PANELS=54 "$exe" states six)
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/rows" "$work/rows-data" rows p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
python3 "$here/rows.py" "$qa/grouped" "$qa/rows" "$work/rows-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/rows-data" rows export
python3 "$here/channels.py" "$work/channels" "$qa/rows" "$work/rows-data" rows
```

[Sizes](../../results/norm-rows/sizes.csv) include the additional words, range entries, actual serialized proofs, token files and reusable material. The comparison strips the old variable-length labels, checks each histogram total and requires the exact same quotient histogram, keys, high words and attention commitment. [Transport](../../results/norm-rows/transport.csv) is measured on verified packets using [the original reversible codec](#measure-channel-grouping-on-verified-packets). The verifier consumes restored bytes. No hiding property follows from omission of the labels.

## Check committed winning keys

After extracting the interval archive and building the standalone verifier in [the first section](#verify-public-examples-without-model-matrices), apply the selected overlay directly to four copies of the interval examples.

```sh
mkdir "$work/selected"
for name in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$name" "$work/selected/"
done
tar xf "$b/results/selected-keys/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/selected-keys" selected
python3 "$here/check.py" "$exe" "$work/selected" "$work/selected" selected
cmp "$work/selected/rejections.csv" "$b/results/selected-keys/rejections.csv"
```

[The two sumchecks](../../../../research/intents/I0166-selected-keys.md) replace the index list for all heads with one scatter over keys followed by a query over the committed address bits. The same selected key must enter the reference score, correction at the diagonal and omitted winner. The order check allows ties and equality to the current position. All padded slots carry the zero address. Two bit planes fit in the 1,024 channels of each new state polynomial. The four original commitment groups and the QA catalog are unchanged in number. The state catalog and both transcript domains change.

The [fresh p54 checks](../../results/selected-keys/relations.log) include a future key, a nonbinary entry, a nonzero padded address and a nonzero unused head bit. From the private replay directory with the selected state catalog, use the same test executable as for [the row check](#check-committed-normalization-rows).

```sh
AKITA_STATE=1 AKITA_QA=selected AKITA_PANELS=54 AKITA_BASIS=shared "$testbin" --ignored row_coupling --nocapture --test-threads 1
```

To generate proofs after preparing [the inputs](#generate-and-check-the-comparison), [the grouped control](#check-the-grouped-trees), [the normalization row control](#check-committed-normalization-rows) and [the reversible codec](#measure-channel-grouping-on-verified-packets), use

```sh
mkdir -p "$qa/selected/keys" "$work/selected-data"
cp "$qa/keys"/qa-*.akita "$qa/selected/keys/"
(cd "$qa/selected/keys" && AKITA_QA=selected AKITA_PANELS=54 "$exe" states six)
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/selected" "$work/selected-data" selected p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
python3 "$here/selected.py" "$qa/rows" "$qa/selected" "$work/selected-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/selected-data" selected export
python3 "$here/channels.py" "$work/channels" "$qa/selected" "$work/selected-data" selected
python3 "$here/matched.py" "$gpu" "$root" "$qa/grouped" "$qa/rows" "$qa/selected" "$work/selected-data"
```

[The sizes](../../results/selected-keys/sizes.csv) charge the complete packet, private bit words, new reduction messages and reusable bytes separately. The reader checks that both histograms, high corrections, the QA commitment and signed digit commitment are unchanged. [The rotating comparison](../../results/selected-keys/matched.csv) runs each mode once in each order position on two requests and checks all 16 files of each new public example against the corresponding control. These timings include startup, tracing the fixed sequence, proving, I/O and, in a separate process, verifying. They omit registration, original response generation and [optional transport encoding](../../results/selected-keys/transport.csv). [The four check runs](../../results/selected-keys/checked/compare.csv) also recompute retained contractions and should be used for correctness only.

## Check committed lookup counts

After [the initial extraction and standalone build](#verify-public-examples-without-model-matrices), use a separate set of copies of the interval examples.

```sh
mkdir "$work/counts"
for name in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$name" "$work/counts/"
done
tar xf "$b/results/multiplicities/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/multiplicities" counts
python3 "$here/check.py" "$exe" "$work/counts" "$work/counts" counts
cmp "$work/counts/rejections.csv" "$b/results/multiplicities/rejections.csv"
```

[The lookup reduction](../../../../research/intents/I0167-multiplicities.md) keeps the selected-key proof's scalar and fraction trees. The state commitment gains the binary digits for every histogram, in table order, then digit from least to most significant, then row. The attention range tables come first, followed by residual quotient counts and the state range table. The public QA file starts with 8,192 bytes of quotient support, with the low bit of each byte first. Each private quotient count is the true multiplicity less its public bit. No histogram precedes the state bytes.

Each table reduction sends 32 roots, then the product rounds at depths 5 through 20. A zero digit contributes a known factor of the nonzero comparison point. The verifier checks the weighted product after accounting for these factors and the public copies of occupied quotients. At the state reduction it checks the terminal digit read, bitness, exact totals and a zero subtotal on unsupported rows. The prover combines the first 16 coordinates across the 32 bits using an additional quadratic term for the bitness expression. The verifier computes the row moment in 16 steps, reads the bitmap once for its projection and never reconstructs the private multiplicities.

[The fresh tests](../../results/multiplicities/relations.log) exercise row zero, nonbinary carry, incorrect support and a count permutation with the original total. Use the p54 private replay directory and the counts catalog with the same ordinary test executable as for the [committed row proof](#check-committed-normalization-rows).

```sh
AKITA_STATE=1 AKITA_QA=counts AKITA_PANELS=54 AKITA_BASIS=shared "$testbin" --ignored row_coupling --nocapture --test-threads 1
```

After [generating the selected-key control](#check-committed-winning-keys), regenerate the matched data using

```sh
mkdir -p "$qa/counts/keys" "$work/count-data"
cp "$qa/keys"/qa-*.akita "$qa/counts/keys/"
(cd "$qa/counts/keys" && AKITA_QA=counts AKITA_PANELS=54 "$exe" states six)
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/counts" "$work/count-data" counts p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
python3 "$here/counts.py" "$qa/selected" "$qa/counts" "$work/count-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/count-data" counts export
python3 "$here/channels.py" "$work/channels" "$qa/counts" "$work/count-data" counts
```

[The accounting check](../../results/multiplicities/sizes.csv) compares every support bit to the reference histogram, recomputes the original block lengths and checks the unchanged attention commitment, high words, request, prediction data and trace digest. The proofs still disclose the support and weighted residues. [The transport comparison](../../results/multiplicities/transport.csv) decodes each public stream exactly.

## Check committed high words

Use the [plain build and interval examples](#verify-public-examples-without-model-matrices) and make a new copy for this format. The four archived runs use neither the original Q10 weights nor private state for verification.

```sh
mkdir "$work/slots"
for name in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$name" "$work/slots/"
done
tar xf "$b/results/channel-slots/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/channel-slots" slots
python3 "$here/check.py" "$exe" "$work/slots" "$work/slots" slots
cmp "$work/slots/rejections.csv" "$b/results/channel-slots/rejections.csv"
```

[The signed high table](../qwen-fold/slots.inc) has its own Signed<8> commitment and shares the Signed<16> state opening through Akita's grouped interface. Its point is independent of the state's point. The QA commitment still covers the same signed words, now with an 8,192-byte bitmap followed by the commitment in the QA file. The state file carries the original 57 energy vectors and any extra public rows, then this suffix.

- 68,352 directory bytes, starting with two 1,024-bit entries per residual step, then 120 entries of 128 bits per attention layer. Low bits come first in each byte. The first residual input and the 24 attention remainder planes cannot have high words.
- 255 little-endian u32 counts. Count every signed slot shifted by 127, each difference between adjacent allocated inputs at the same channel with the same shift and padding at row 127. A change with just one allocated side follows from its absolute bound.
- Two commitments of 256 bytes each, for the high table and state.

The padded heights 64, 256 and 1,024 use 8, 12 and 20 polynomials of 1,024 slots each. The padded range trees cover 16,384, 16,384 and 32,768 slots including differences. Both capacities must suffice. Exceeding a cap returns an error. A caller can choose [the counts format](#check-committed-lookup-counts) when the directory is too dense. The directory, histogram, energies, lookup support and weighted sums remain visible. See [I0168](../../../../research/intents/I0168-channel-slots.md) for the two mixed targets, individual terminal corrections and the time-first projection.

For the [fresh substitutions](../../results/channel-slots/relations.log), run the ordinary test binary with the p54 raw data and state catalog for this mode. Each swap preserves the support and absolute value histogram.

```sh
AKITA_STATE=1 AKITA_QA=slots AKITA_PANELS=54 AKITA_BASIS=shared "$testbin" --ignored row_coupling --nocapture --test-threads 1
```

After generating the [counts control](#check-committed-lookup-counts), use the same Q10 input directories and Python with NumPy and Blosc. Use a new working directory under `$qa` for each mode. The slots catalog needs no changes to the pinned library.

```sh
mkdir -p "$qa/slots/keys" "$work/slot-data"
cp "$qa/keys"/qa-*.akita "$qa/slots/keys/"
(cd "$qa/slots/keys" && AKITA_QA=slots AKITA_PANELS=54 "$exe" states six)
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/slots" "$work/slot-data" slots p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
python3 "$here/slot_cost.py" "$qa/counts" "$qa/slots" "$work/slot-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/slot-data" slots export
```

[The accounting check](../../results/channel-slots/sizes.csv) derives every directory bit and signed histogram entry from the older public lists. It checks the unchanged input and commitments, predicts the reduction length and records the other size changes separately. Transport uses the reversible shuffle on hints, state and QA, always decoding and checking exact bytes. Restore each of those files before verifying. [The additional runs](../../results/channel-slots/checked/compare.csv) use `AKITA_HOLD=check` and check every retained contraction.

[The timing breakdown](../../results/channel-slots/times.csv) includes the common state opening once. Use `python3 "$here/slot_times.py" "$qa/slots" "$work/slot-data"` after computing the sizes. The pair count refers to the projected high-table buffer and excludes other working storage.

For the [planner estimates](../../results/channel-slots/layouts.csv), use the libraries of the plain build. This compares output witness lengths and payload estimates. The timed proof uses only the state and high combination with the high group committed first. Planning three groups can take substantially longer than proving the examples.

```sh
deps="$work/plain/target/release/deps"
set --
for lib in akita_config akita_error akita_challenges akita_params akita_planner akita_schedules
do
  path=$(find "$deps" -name "lib$lib-*.rlib")
  test -f "$path" || exit 1
  set -- "$@" --extern "$lib=$path"
done
rustc +1.99.1 --edition 2021 -O -D warnings -L "dependency=$deps" "$@" "$here/layouts.rs" -o "$work/layouts"
"$work/layouts" > "$work/estimates.csv"
cmp "$work/estimates.csv" "$b/results/channel-slots/layouts.csv"
```

## Check packed range and fraction calls

Use the [plain build and interval examples](#verify-public-examples-without-model-matrices) and make a new copy for this format. The four archived runs use neither the original Q10 weights nor private state for verification.

```sh
mkdir "$work/packed"
for name in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$name" "$work/packed/"
done
tar xf "$b/results/packed/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/packed" packed
python3 "$here/check.py" "$exe" "$work/packed" "$work/packed" packed
cmp "$work/packed/rejections.csv" "$b/results/packed/rejections.csv"
```

[Aligned scalar calls](../qwen-fold/packed.inc) keep the histogram boundaries and use high coordinates for call weights. The low coordinates feed the original local checks. [The fraction path](../qwen-fold/qa_pairs.inc) checks two blended children for each pair of layer pairs. [The measured sizes](../../results/packed/sizes.csv) separate the changes to the product messages from the variable lengths of other proofs. The skipped buffer is a count of logical extension words removed from the initial gap read only.

To regenerate after [the high-word runs](#check-committed-high-words), retain the same catalogs. For the two [new witness checks](../../results/packed/relations.log) use the test binary in the same p54 fixture as the previous section, with `AKITA_QA=packed`. Both probes regenerate all messages through the state equation. The [separate packet mutations](../../results/packed/rejections.csv) include every range and fraction child pair and every gap claim at full height.

```sh
mkdir -p "$qa/packed" "$work/packed-data"
cp -R "$qa/slots/keys" "$qa/packed/"
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/packed" "$work/packed-data" packed p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
python3 "$here/packed.py" "$qa/slots" "$qa/packed" "$work/packed-data"
python3 "$here/tree_times.py" "$qa/slots" "$qa/packed" "$work/packed-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/packed-data" packed export
```

[Phase times](../../results/packed/phases.csv) charge gap work separately from the scalar ranges. The peak stage is the first footprint sample recording the process maximum. The earlier build had no individual range-level samples. Blank live sizes mean unavailable. The end-to-end maximum is the one in [the full comparison](../../results/packed/compare.csv). Directory names provide the variant labels. In a different working directory run `compare.py` with `AKITA_HOLD=check` and p54, p216, p1001 and pmax to repeat the [retained contraction check](../../results/packed/checked/compare.csv).

## Check all residual scales

Use the [plain build and interval examples](#verify-public-examples-without-model-matrices) and make a new copy for this format. The four archived runs use neither the original Q10 weights nor private state for verification.

```sh
mkdir "$work/reciprocals"
for name in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$name" "$work/reciprocals/"
done
tar xf "$b/results/reciprocals/delta.tar.xz" -C "$work"
python3 "$here/changes.py" "$exe" "$work" "$b/results/reciprocals" reciprocals
python3 "$here/check.py" "$exe" "$work/reciprocals" "$work/reciprocals" reciprocals
cmp "$work/reciprocals/rejections.csv" "$b/results/reciprocals/rejections.csv"
```

[The dual representation](../qwen-fold/reciprocals.inc) uses 57 spare columns in the norm table and reserves 171 time vectors in the existing high group. The second encoding supplies the late, weighted scale read. The copy test uses independent stage and time challenges. Only the field value decoded from this auxiliary representation is used. The checked norm distances establish rounding. The available high-channel budgets are 8,021, 12,117 and 20,309 before the adjacent-difference cap. Inputs exceeding a cap are rejected.

After [the packed runs](#check-packed-range-and-fraction-calls), use the same input and commitments to the model. Use a fresh directory for every command that writes a report.

```sh
mkdir -p "$qa/reciprocals" "$work/scale-data"
cp -R "$qa/packed/keys" "$qa/reciprocals/"
AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$qa/reciprocals" "$work/scale-data" reciprocals p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
python3 "$here/reciprocals.py" "$qa/packed" "$qa/reciprocals" "$work/scale-data"
python3 "$here/tree_times.py" "$qa/packed" "$qa/reciprocals" "$work/scale-data"
python3 "$here/changes.py" "$exe" "$qa" "$work/scale-data" reciprocals export
```

[The size check](../../results/reciprocals/sizes.csv) counts the omitted energies and independently reconstructs the root, quotient and two encodings from the prior packet. `wrong_if_floor` counts differing roots if S is divided by eight before the Q/K rule. `wrong_q_if_floor` counts differing scales. The verifier of the new packet never needs the earlier packet. Run the ordinary p54 test with `AKITA_QA=reciprocals` and the other settings as in [the high-word test](#check-committed-high-words) for [the two fresh failures](../../results/reciprocals/relations.log). The additional [retained checks](../../results/reciprocals/checked/compare.csv) use the same four cases as before.

The [rotation](../../results/reciprocals/matched.csv) requires the three completed cases under the indicated directories, including their keys. It uses one executable for the three variants, two requests and three cyclic orders. All 16 public files must match their ordinary counterparts. Record the physical footprint from the corresponding ordinary verification logs with the same executable.

```sh
python3 "$here/matched.py" "$gpu" "$root" "$qa/channel-slots" "$qa/packed" "$qa/reciprocals" "$work/scale-data" reciprocals
python3 "$here/verify_samples.py" "$qa/reciprocals" "$work/scale-data" "$work/scale-data"
```

## Verify a request with a shared Akita opening

Use the unmodified Akita checkout and the standalone executable from [the public example](#verify-public-examples-without-model-matrices). Every variant below uses the same Q10 requests. In group order W is the registered model, D the input-dependent digits, A the attention table, H the high corrections, L the late weighted lookup and S the residual and normalization state. A slash separates two independent Akita openings. The public proof for each opening contains its own argument for every listed group.

| `AKITA_QA` | Groups in order | Scalar trees | Quotient support |
| --- | --- | --- | --- |
| `reciprocals` | WD / A / HS | Separate histograms | Public |
| `batched` | WD / AHS | Separate histograms | Public |
| `single` | WDAHS | Separate histograms | Public |
| `late` | WD / AHLS | Separate histograms | Committed |
| `lateall` | WDAHLS | Separate histograms | Committed |
| `split` | WD / AHLS | Multiple roots through depth 26 | Committed |
| `joined` | WDAHLS | Multiple roots through depth 26 | Committed |
| `wide` | WD / AHLS | Multiple roots through depth 27 | Committed |
| `wideall` | WDAHLS | Multiple roots through depth 27 | Committed |

In the last six modes, the commitment L comes after the range coefficients but before the offset and pole challenges. The other commitments precede the application challenges. The model and digit openings can be completed before the range proof when the groups are split. In the single opening the original model and digit claims remain live to the end. No group borrows another group's evaluation point. The earlier state and attention opening checks still supply distinct final constraints.

Restore one of the eight new examples by copying the interval requests. Remove the superseded files only from the new copies. Each delta is relative to the original interval archive. No intermediate versions of the packet are needed. Use a fresh destination for each replay.

```sh
v=wide
data="$b/results/$v"
mkdir "$work/$v"
for c in p54 p54-jp p1001 wiki00
do
  cp -R "$work/interval/$c" "$work/$v/"
  d="$work/$v/$c/public"
  rm "$d/qa-opening" "$d"/qa-*.akita
  case "$v" in single|lateall|joined|wideall) rm "$d/opening" ;; esac
done
tar xf "$data/delta.tar.xz" -C "$work"
export AKITA_PUBLIC_SETUP=prefix AKITA_QA_READER=terminal AKITA_DIGIT_READER=terminal
python3 "$here/changes.py" "$exe" "$work" "$data" "$v"
python3 "$here/check.py" "$exe" "$work/$v" "$work/$v" "$v"
cmp "$work/$v/rejections.csv" "$data/rejections.csv"
(cd "$work/$v/p1001/public" && AKITA_PANELS=prefix AKITA_STATE=1 AKITA_QA="$v" AKITA_BASIS=shared AKITA_ATTN=host "$exe" verify six request)
```

The four examples cover two short traces, a long answer and a long prompt. The separate files in `public` are all the verifier receives. The standalone verifier checks the registration, request, greedy output, the algebraic transcript and all Akita openings. The replay also tests mismatched claim order and evaluation points. The application is unmasked. In particular the high correction directory, associated histogram and head hints are still public. The alternative `cover` representation in the full runs also carries explicit embeddings and intermediate words. It is excluded from these four small archives.

The [cyclic comparisons](../../../../research/observations/O0048-opening-peaks.md) cover one long prompt and one long response. Each of the eight formats in the table after `reciprocals` has a replay log next to its archive. For example, [wideall](../../results/wideall/replay.log) includes the stock replay and the seeded final opening. Across the eight formats the two verifiers agreed on 32 positive controls and 1,974 negative cases. The [earlier encodings](../../results/multiple-roots/controls.log) also reproduce their rejection tables with the same stock executable.

### Verifier memory

The environment settings above use only the original Akita API. `prefix` builds a schedule-specific direct prefix after the application checks. The terminal readers evaluate the attention and digit coefficient vectors at their actual last points. Set a reader to `compare` to reproduce its dense reference alongside it. The verifier does not use the prover's partials. [I0173](../../../../research/intents/I0173-verifier-setup.md), [I0174](../../../../research/intents/I0174-terminal-weights.md) and [I0177](../../../../research/intents/I0177-terminal-digits.md) give the conditions for these changes.

[The bounded page experiment](../../../../research/intents/I0176-public-pages.md) uses a separate copy. Akita at the pinned revision supports a prepared terminal artifact for scalar Q128. For these fp64 schedules [pages.py](pages.py) adds a constructor that derives the terminal transform locally from the original seed. It also instruments the direct scan in the copy. No external cache, matrix, supplied responses or trusted file is used. Only the last opening is paged. An earlier WD opening still uses its direct prefix.

```sh
python3 "$here/pages.py" "$akita" "$work/plain" "$work/pages"
(cd "$work/pages" && cargo +1.99.1 build --locked --release --bin akita-fold-check)
pages="$work/pages/target/release/akita-fold-check"
(cd "$work/$v/p1001/public" && AKITA_PANELS=prefix AKITA_STATE=1 AKITA_QA="$v" AKITA_BASIS=shared AKITA_ATTN=host AKITA_PAGES=on "$pages" verify six request)
mkdir "$work/$v/pages-test"
AKITA_PAGES=on python3 "$here/check.py" "$pages" "$work/$v" "$work/$v/pages-test" "$v"
cmp "$work/$v/pages-test/rejections.csv" "$data/rejections.csv"
python3 "$here/page_times.py" "$pages" "$exe" "$work/$v" "$data" "$work/$v/page-data" "$v" p54 p54-jp p1001 wiki00
```

`page_times.py` uses macOS `/usr/bin/time -l`. Each invocation starts a separate verifier process. First run the stock verifier and the instrumented direct and page implementations with both digit readers. Compare all seven answers in order, every sampled page to its full prefix and every reduced index weight to the full domain. Then rotate the four combinations of setup and digit reader. The two longest comparisons use four orders. Entries at block zero are controls. Their memory includes redundant calculations. `AKITA_PAGES=audit` also tests incorrect and incomplete obligations. The full implementation rejects an unclosed obligation in both modes.

### Regenerate proofs and count bytes

Keep the inputs, setup seed, registration and files used by [the reciprocal control](#check-all-residual-scales). [The 18 grouped catalogs](../../results/aligned-openings/catalogs.tar.xz) and their [digests](../../results/aligned-openings/catalogs.csv) let this run skip offline planning. Extract them in a separate directory from the model catalogs. Each comparison copies only its specific state catalog into the public proof.

```sh
mkdir "$work/catalogs"
tar xf "$b/results/aligned-openings/catalogs.tar.xz" -C "$work/catalogs"
for v in joined split wide wideall late lateall single batched
do
  out="$qa/$v"
  data="$work/$v-data"
  mkdir -p "$out/keys" "$data"
  case "$v" in
    batched) cp "$work/catalogs"/state-*.akita "$out/keys/" ;;
    single) cp "$work/catalogs"/all-*.akita "$out/keys/" ;;
    late|split|wide) cp "$work/catalogs"/late-[0-9][0-9].akita "$out/keys/" ;;
    lateall|joined|wideall) cp "$work/catalogs"/late-*-*.akita "$out/keys/" ;;
  esac
  AKITA_HOLD=full python3 "$here/compare.py" "$gpu" "$root" "$out" "$data" "$v" p54 p54-jp p216 wiki00 p1001 wiki23 p1024 pmax
  python3 "$here/roots.py" "$qa/reciprocals" "$out" "$data" "$v"
  python3 "$here/tree_times.py" "$qa/reciprocals" "$out" "$data"
done
python3 "$here/compare_groups.py" "$work/grouped.csv" "$qa"
python3 "$here/verification.py" "$gpu" "$qa/joined" "$work/joined-data" "$work/terminal-data" joined
python3 "$here/matched.py" "$gpu" "$root" "$qa/late" "$qa/split" "$qa/joined" "$work/split-data" split
python3 "$here/matched.py" "$gpu" "$root" "$qa/reciprocals" "$qa/batched" "$qa/single" "$work/single-data" single
python3 "$here/matched.py" "$gpu" "$root" "$qa/split" "$qa/wide" "$qa/wide" "$work/wide-data" wide
```

Use Python with `blosc` for `roots.py`. It checks every retained public input and the main commitment bytes, derives removed payloads from the earlier packet and round counts and tests restored transport bytes. A packet excludes the token request and fixed files. `total_B` includes both. Compression does not change the bytes supplied to the verifier. `AKITA_HOLD=check` reproduces the held projections. `AKITA_PAIR_LEVEL=retain` retains the full pair layer on wide trees. The rotating runs compare every public file to the original run. The label `retain` refers to the same `wide` transcript as the recomputing prover.

The catalogs were generated by [layouts.rs](layouts.rs) using `roots` or `late` with the three old state and attention profiles and the six model profiles in the working directory. For the first three cases use the original planner. For the last six use [align.py](align.py) on a temporary copy of the pinned planner crate before compilation. It limits only two opening dimensions of the 24-variable sources. [O0040](../../../../research/observations/O0040-aligned-openings.md) explains this condition. The `inspect` and `capacities` commands accept the resulting catalog filenames on the command line with the stock library. All measurement builds use the original planner and catalog validator.

Compare [the opening bytes](../../results/multiple-roots/grouped.csv) with the public catalog charged separately. Run `python3 "$here/reader_summary.py" "$work/terminal-data"` on the output directory of `verification.py` and the same script on each output directory of `page_times.py`. Use a fresh directory for each run. The summary includes only measurements after block zero. [O0044](../../../../research/observations/O0044-verifier-peaks.md) describes the two independent sets of verifier measurements.

## Check the Q10 gap bounds

For the [layer certificates](../../../../research/intents/I0184-score-bounds.md) use only the public model files from the p54, p216 and p1001 examples above. The generator writes new CSV files. The checker also works on the [archived tables](../../results/score-bounds/bounds.csv) and reads no private projections.

```sh
mkdir "$work/bounds"
python3 "$here/score_bounds.py" "$work/$v" "$work/bounds"
python3 "$here/check_scores.py" "$work/$v" "$work/bounds"
```

The [weights](../../results/score-bounds/pairs.csv) include a common value per pair and separate Q and K values for each lane. The [scale classes](../../results/score-bounds/scales.csv) cover the whole reciprocal interval. The [examples](../../results/score-bounds/witness.csv) are local inputs to normalization, not prompts.

## Linear reads, paired slacks and shared levels

These are alternative Q10 proof formats. All use the existing public model and pinned Akita schedules. The proof tree heights follow the actual number of positions in the request. The [linear reduction](../../../../research/intents/I0182-linear-planes.md) alone is selected by `linear`. Select `cut` to add [scalar](../../../../research/intents/I0186-cut-forest.md) and [fraction](../../../../research/intents/I0187-cut-fractions.md) upper levels at height 1,024. The forms ending in `all` also place the model in the common opening. See [O0053](../../../../research/observations/O0053-shared-levels.md) for complete cyclic comparisons and the packet breakdown. The [late schedules](../../results/linear-planes/grouped.csv) are shared by these formats.

The `paired` and `chunked` controls use two openings. They rely on [visible live weights](../../../../research/intents/I0180-slack-weights.md) and a separate, shifted padding check. The latter partitions the late residue table by groups of four layers at full height. The [scaling table](../../results/chunked-residues/scaling.csv) concerns the lookup alone. [O0054](../../../../research/observations/O0054-counter-removal.md) reports the conditions. The [marked examples](../../results/saturated-gaps/exceptions.csv) deliberately add an unnecessary flag on an honest zero or force a wrong digit. The two encodings of an honest zero can both be valid.

Use the directory Z with the interval examples already restored. The following commands apply each delta to a copy of the corresponding public directory. The copied packet initially includes the old separate attention opening and catalog. Remove those before applying the delta. Keep the original interval examples intact. Use the plain reader VERIFY and optionally the page reader PAGES. Here R is the absolute path to the results directory and this script runs from the causal source directory.

```sh
export AKITA_PUBLIC_SETUP=prefix AKITA_QA_READER=terminal AKITA_DIGIT_READER=terminal
for v in paired chunked linear linearall cut cutall
do
  mkdir "$Z/$v"
  for c in p54 p54-jp p1001 wiki00
  do
    cp -R "$Z/interval/$c" "$Z/$v/"
    rm "$Z/$v/$c/public/qa-opening" "$Z/$v/$c/public"/qa-*.akita
    case "$v" in *all) rm "$Z/$v/$c/public/opening" ;; esac
  done
  tar xf "$R/$v/delta.tar.xz" -C "$Z"
  python3 changes.py "$VERIFY" "$Z" "$R/$v" "$v"
  mkdir "$Z/$v/rechecked"
  python3 check.py "$VERIFY" "$Z/$v" "$Z/$v/rechecked" "$v"
  cmp "$Z/$v/rechecked/rejections.csv" "$R/$v/rejections.csv"
done
python3 exceptions.py replay "$VERIFY" "$PAGES" "$Z" "$Z" "$Z" "$R/saturated-gaps"
```

The two readers agreed on 24 positive packets and 1,584 modifications per reader. The [additional 100 checks](../../results/saturated-gaps/restored.csv) include both readers. The [old controls](../../results/slack-weights/controls.log) retain separate records for 19 earlier proof formats. The performance runs use local mixed CPU and Metal processing and do not predict a CUDA end-to-end comparison.
