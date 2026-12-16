# Length-dependent public attention proofs

Use a scratch checkout and environment from [the public paired proof](../sink-proof/README.md). SINGLE contains the late catalog of that experiment. FIXTURES is the [frozen mask export](../sink-quality/README.md) and BUILD is fresh. Use absolute paths and Python with NumPy. With AKITA_QA and CARGO_TARGET_DIR unset run from this directory

```sh
here=$PWD
bash build.sh "$AKITA" "$BUILD"
cd "$BUILD"
cp "$SINGLE/late.akita" .
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
python3 -Bu "$here/trials.py" "$BUILD/target/release/strip-proof" "$FIXTURES/full" "$here/../../results/strip-proof"
```

[The build](build.sh) takes the shared field, proof and integer arithmetic from the 1024 control. It uses a distinct domain, includes the policy index and real length in the digest, and requires only full heads. [domain.rs](domain.rs) folds two causal heads onto one rectangle. Each decreasing power-of-two strip is aligned in the low variables, with a contiguous high-variable interval. A recursive traversal visits only intersecting equality subtrees for that interval. Generate a separate weighted terminal contraction for the two visible orientations by running prefixes. See [I0438](../../../../research/intents/I0438-exact-strips.md) for the packing argument.

For real length T the padded control uses P=bit_ceil(T) and 224P²+256P slots with empty positions of weight and gap zero. Only the occurrence tree pays for missing tokens. Exact uses N=224T(T+1) slots. Slack chooses, among ceil(N/2ᵏ)·2ᵏ with k from 0 through 21 and at most 1% extra slots, the smallest paired reduction byte count, breaking ties toward fewer slots. In all three cases decompose the slot total greedily into powers of two capped at 2²¹. A 2ᵇ block costs 16(b²+4b+2) bytes. Add 560 bytes for the final table. The common table and polynomial opening have the same dimensions across lengths.

[Trials](trials.py) checks the original bytes and slices every head by time. The [prefix hashes](../../results/strip-proof/fixtures.csv) are fixed per length. The 345 case rotates all three methods three times. Each other length alternates padded and slack in four pairs. Every proof has a separate reader. Warm producer includes reconstructing the true integer outputs, forming each advice word, projection, histogram, commitment, occurrence reductions, table and opening including response binding. Warm verification includes checks after reading public data, response and side bytes. Setup, file transfer and public binding are separate. Wall covers the process, RSS is peak resident bytes. The [summary](../../results/strip-proof/summary.csv) compares medians and within-round ratios. All times are local seconds. The scripts resume completed trials in unchanged scratch directories only.
