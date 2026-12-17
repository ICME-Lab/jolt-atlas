# I0559 — complete policy replay

Prepare the [once24 model, task cache and fixed data](../short-prefix/README.md). Use the identical environment. Keep its working directory as the third argument. The script stores local arrays under the sibling connected-claim directory. Its public output contains aggregates and digests.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p ../../results/connected-claim
python3 -Bu readout.py "$QWEN" "$TEST" "$WORK/short-prefix" ../../results/connected-claim
```

[readout.py](readout.py) verifies hashes, decisions and the first difference with the earlier independent generation, as well as the raw-to-rounded score interval for every token. It checks the strict list order, maximal outsider and tie break. Policy hashes cover the entire prediction list. The per-target scratch columns are predicted ID, exact nucleus length, four prefix lengths in prefix.csv order, derived decision ceiling, and lower and upper retained counts at that ceiling. first_or_end is zero-based with length for no difference. Prefix lengths are minimized independently within the four tests. A ceiling above the next score is legitimate. The decision search verifies it is maximal within the prefix constraint. A tie still requires the lower ID first. The ordered prefix and all outsider tests must be bound to the same query.

See [O0261](../../../../research/observations/O0261-connected-claim.md).
