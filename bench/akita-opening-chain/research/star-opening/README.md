# I0568 — minimum sparse star rows

Retain the [public replay](../connected-claim/README.md) and [native vocabulary fixtures](../vocabulary-proof/README.md) in sibling scratch directories. Run this script on Apple silicon using the same MLX and NumPy environment with assertions enabled.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p ../../results/star-opening
python3 -Bu scan.py "$WORK/vocabulary-proof" "$WORK/connected-claim" ../../results/star-opening
```

[scan.py](scan.py) checks input hashes, recomputes W radii and exact integer coarse projections, and verifies head and exception counts. It enumerates IDs and times in increasing order, rematches recursively, then takes the unreachable times and reachable IDs in the alternating search from unmatched times. Every matching and cover is checked directly. A double-covered incidence goes to the time center. No time is shared across different requests. An embedding vertex includes every distinct ID from all live prompt and response inputs. Its query is an independent channel vector, and its tags sum weights at all occurrences of the same ID.

Certificate is the SHA-256 of compact JSON containing sorted neighbors by time, selected times, selected IDs and matched time-ID pairs. Regeneration uses the same public fixtures and integer weights. The two algebra checks at sampled channels use the prime 2⁶⁴−59 and Python integer arithmetic. The physical score calculation uses binary32 only under the checked integral operand and absolute sum bounds. All padded columns sum independently rounded powers of two. The transcript estimate is 32 times the difference of the two base-two exponents per request. First rows counts the full 32-row blocks containing any selected ID before the first five challenges, even if its eventual coefficient could cancel.

See [the equations](../../../../research/intents/I0568-star-opening.md) and [O0268](../../../../research/observations/O0268-star-opening.md).
