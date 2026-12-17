# I0557 — recurrent layouts and retuned numerical controls

Use the [same model shape and replay](../prime-clock/README.md). Use a separate empty directory per layout run, the unmodified [Akita revision](https://github.com/LayerZero-Labs/akita/tree/b2a2506e0f3b4f86321106d253c4a8521c434e99) at AKITA, the [same toolchain](../weak-pairs/README.md) and the pinned Cargo.lock. Run the planners sequentially.

```sh
set -e
python3 -Bu ../prime-clock/plan.py "$AKITA" "$WORK/prime-clock/layout"
python3 -Bu plan.py "$AKITA" "$WORK/raised-clock/layout"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -Bu screen.py "$WORK/raised-clock"
```

[plan.py](plan.py) generates catalogs on the two logical heights. Extra is the upper-only control. Half, tight and wide add a code group respectively using signed 12, 13 and 16 bits. Each has width 64 and one extra bit. The numerical charge for U uses p≤2²⁵ to test the unmodified wide_joint map with the true state bound. The ratio 3072 would require an extra reduction if Y keeps 4096. Reach is a symmetric reach of the full sources. The actual balanced encoding at radix 4096 can use a narrower low. Room results are conditional on a direct monomial embedding, coordinated logical words and the indicated root certificates. A cap in the catalog is not an input range proof.

[screen.py](screen.py) uses the earlier policy and changes only the prime candidates above 33420000. Apply the same grid selection to the six affected gate inputs only. Check the signed digit reach and compare two gains against the original synthetic real reference. See [O0259](../../../../research/observations/O0259-raised-clock.md).
