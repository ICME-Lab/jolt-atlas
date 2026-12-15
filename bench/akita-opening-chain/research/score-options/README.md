# Complete Q10 packets with changed transcript order

Use [the standalone preparation](../causal/README.md#verify-a-request-with-a-shared-akita-opening) with the same pinned Akita checkout. The prover and readers use scoresall and a single final opening. The [manifest](../../results/score-options/public.csv) indexes the exact 13 files per case by SHA-256 inside public.tar.xz. Each proof size excludes the request and the reusable material. Each replay creates a fresh directory limited to those public files and validates every hash.

## Replay

With an absolute path VERIFY to the plain standalone verifier run the following from this directory.

```sh
python3 archive.py read options "$VERIFY" "$TMP/mutations"
```

Omit the last path for a positive replay only, including the per-group checks. Use a new destination for a second reader. The environment uses AKITA_STATE=1, AKITA_ATTN=host, AKITA_BASIS=shared, AKITA_PANELS from compare.csv, AKITA_QA=scoresall, AKITA_PUBLIC_SETUP=prefix, AKITA_QA_READER=heads and AKITA_DIGIT_READER=compare. The command inside each public directory is `"$VERIFY" verify six request`. [archive.py](archive.py) selects each protocol variant and runs the mutation checks. The [valid packets](../../results/score-options/valid.csv) and [179 changes](../../results/score-options/reject.csv) agreed in both the ordinary and page-capable readers.

## Measurements

Use the ordinary Metal build RUN, the diagnostic reader EVENTS prepared by [record_events.py](../causal/record_events.py), the same case root and the window catalogs. BASE and COVER contain the respective ordinary and folded public controls, one directory per case. OUT is a new result directory. Use [the original comparison setup](../causal/README.md#regenerate-proofs-and-count-bytes). The fixed prefix heights and the known representative map are part of this experiment.

```sh
python3 requests.py "$RUN" "$EVENTS" ../causal/compare.py "$CASE_ROOT" "$KEYS" "$WORK" "$OUT" "$BASE" "$COVER" direct reduced joint120 all120 folded120 joint116 split120 joint124 suffix combo rotation
python3 summary.py "$WORK" "$OUT" "$RESULTS/folded-cover/one" "$RESULTS/scoresall"
```

- Direct changes interior challenges. Reduced also reconstructs the second endpoint when the first pivot is known to be nonzero. Suffix pools two levels in each family. Combo uses both reduced endpoints and pooling. [O0064](../../../../research/observations/O0064-suffix-overlap.md) accounts for their overlap.
- Joint and split use the indicated local targets at the large comparisons. All120 and folded120 use joint work with reduced endpoints. The latter also uses representative reduction. These prices cover only the comparisons. The [costed reader](../guard-budget/README.md) is a separate experiment.
- [options.csv](../../results/score-options/options.csv) reconciles arithmetic, variable-length work bytes and the final opening. The order and lengths are in contexts.csv.xz. The [three rotations](../../results/score-options/matched.csv) compare the original, dense and folded vocabulary paths without optional work or pooled edges. They exclude the cost of discovering an assignment. See [O0063](../../../../research/observations/O0063-head-rotation.md) for the measured limits.
- [The head reader](../../../../research/observations/O0061-reader-time.md) compares terminal weights using the same proof files. It changes verifier work only.

A local, single-run nonce search has high variance. The [synthetic H100 trials](../cuda-duplex/README.md) measure separately how the device performs the two large work searches. Neither experiment predicts total CUDA proof time.
