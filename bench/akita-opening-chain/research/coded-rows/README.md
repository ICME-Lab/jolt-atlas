# Systematic rows for a native field claim

See [I0273](../../../../research/intents/I0273-coded-rows.md) for the experiment and [O0115](../../../../research/observations/O0115-coded-rows.md) for the scope. From this directory use the [pinned source](../single-root/README.md), Rust 1.99.1, Python 3 and separate empty output and work directories.

```sh
python3 -B screen.py "$OUTPUT" "$WORK" "$AKITA"
```

The script builds the [layout config](../causal/layouts.rs) and [planner](../layer-groups/plan.inc) at W13 and signed 16. The power-of-two split in cuts.csv is an intersection count. It includes inner images even where whole-block outer precomputation would be possible. Digits refer to physical Akita digits, symbols to 16-bit application words, and GB to decimal bytes. A zero in the Q column denotes the deterministic interpolation control. A least row minimizes the draw count only among equal-sized buckets at that rate. Regeneration totals count one multiplication per coefficient of a direct matrix product.
