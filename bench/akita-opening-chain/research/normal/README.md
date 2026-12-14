# Residual and normalization proof for the Q10 panel verifier

[I0146](../../../../research/intents/I0146-residual.md) gives the integer assumptions. [I0147](../../../../research/intents/I0147-residual-product.md) describes the proof. [O0008](../../../../research/observations/O0008-residual-tradeoff.md) compares the whole requests including auxiliary data. The integer inference, checkpoint, greedy tie rule and original low digits are fixed across both rows of a pair.

## Verify the two public examples

Run from the root of this repository with Rust 1.99.1 and an unmodified [Akita checkout](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99) at the absolute path in `akita`. The verifier needs no model weights, private trace, Metal device or Python inference runtime. The files in the archive include the public requests, registered commitments and verifier parameters. A caller using a different package must select the expected request and model independently.

```sh
b="$PWD/bench/akita-opening-chain"
here="$b/research/normal"
fold="$b/research/qwen-fold"
data="$b/results/normal"
work=$(mktemp -d)
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
"$fold/build.sh" "$akita" "$work/plain"
exe="$work/plain/target/release/akita-fold-check"
tar xf "$data/public.tar.xz" -C "$work"
for name in p54 p54-jp
do
  (cd "$work/$name" && AKITA_PANELS=54 AKITA_STATE=1 AKITA_BASIS=shared AKITA_ATTN=host "$exe" verify six request)
done
python3 "$here/check.py" "$exe" "$work/p54" "$work/p54-jp" "$work"
cmp "$work/rejections.csv" "$data/rejections.csv"
```

The two cases use 54 and 26 live positions. The plan pads the time axis to 64. The independent reader checks 17 and 11 response tokens respectively. [Changes](../../results/normal/rejections.csv) include a count-preserving edit of the histogram, a row energy beyond the allowed bound, duplicate and invalid sparse indices, splices between requests, missing or trailing data, the wrong mode and changes to both openings. These check the implementation on specific messages.

## Repeat the paired measurements

Use the [panel, next-token, cover and prefix instructions](../qwen-fold/README.md) to prepare `root` with p54, p54-jp, p216, p1024, pnext/wiki00, pmax and p1001. Use the corresponding registration, joint and matrix catalogs, original proof files, p54 weight tiles, resident keys in `root/keys` and the cover maxima at `root/maxima.bin`. The scan also uses pnext/wiki01, wiki07, wiki16 and wiki23. Run with Python 3.11 or later, NumPy and macOS for the Metal measurements. Use fresh work and result directories.

```sh
mkdir "$work/compare" "$work/compare/keys" "$work/results"
(cd "$work/compare/keys" && AKITA_PANELS=54 "$exe" states six)
cmp "$work/p54/state-16.akita" "$work/compare/keys/state-16.akita"
python3 "$here/scan.py" "$root" "$work/results" p54 p216 p1024 pmax wiki00 wiki01 wiki07 wiki16 wiki23
AKITA_METAL=1 "$fold/build.sh" "$akita" "$work/metal"
gpu="$work/metal/target/release/akita-fold-check"
python3 "$here/compare.py" "$gpu" "$root" "$work/compare" "$work/results"
```

See [bounds](../../results/normal/residual.csv) and [measurements](../../results/normal/compare.csv). Every `infer` and `verify` entry ran in a separate process. The measured verifier used Metal for attention. Each state proof was checked again using the portable host verifier. The panel profile controls the permitted position and response counts and the corresponding public catalog. The residual plan uses 16, 18 or 20 variables with 171 polynomials. `AKITA_STATE=0` is the original path. Enable the additional proof with `AKITA_STATE=1` at both ends.

- `packet_B` counts hints, digit commitment, main reduction and opening plus the state file, product reduction and new opening. It excludes the request, fixed public model and catalogs. Counts of 0 for the three extra files mean absence.
- `state` binds the count table, row energies, sparse high parts and Akita commitment before the first model challenge. Cover mode also supplies the final normalized rows. The product proof reads a digest including the earlier reduction. Q, K and V are still public. These measurements make no privacy claim.
- `prover_s` and `verifier_s` are cold process wall time from macOS `/usr/bin/time -l`. Peaks are the reported peak memory footprint in bytes. `online_ns` sums request, trace, digit commitment, binding, application, claims, opening and writing. Subphase times overlap these totals. The one run per configuration on an M3 Pro measures the direction of the tradeoff in this setup. It cannot establish comparative GPU throughput.
- The original proof bytes must match the input files. The paired run checks the digit commitment and the retained hint bytes against the same request. The high-part bounds, total lookup count and assumed field sampling are separate from the cryptographic security of a full protocol.
