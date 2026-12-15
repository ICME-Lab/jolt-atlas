# Virtual low digits

For [O0092](../../../../research/observations/O0092-aligned-shift.md) use the policy and KL.bin of the unpacked [Maverick worker](../maverick-products/README.md). Set HERE to the absolute path of this directory and OUT to an empty output directory. Use Python with NumPy, CPU PyTorch and assertions enabled. No weight file is required.

```sh
PYTHONPATH=. python3 -B "$HERE/price.py" "$OUT"
python3 -B "$HERE/align.py" "$OUT"
```

The first script measures widths and counts using a distinct table per width and exact high digits. The second considers scaled products and includes one more lookup for the Q/K clamp in the separate design. Its bounds use the model operands and the shift cap for each projection. The inventory is logical. It excludes padding, storage for running sumchecks, PCS setup, the rest of the integer trace and all final openings.
