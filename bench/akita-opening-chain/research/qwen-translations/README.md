# Q10 gate reconstruction

The [test](replay.py) uses the previously emitted Q10 packed streams, their model files and their public requests. See the [Q10 generator](../qwen-fold/trace.py) and [octal code](../qwen-fold/gate.py). Set BASE to the directory containing p54-jp, p54-en, p54, p216, p1024 and p1001, each with files input.bin, model and request. Use the panel capacities 54, 54, 54, 216, 1024 and 1024 and the prefix schedule for p1001. Run with NumPy and assertions.

```sh
mkdir -p "$OUT"
python3 -B replay.py "$BASE" "$OUT" >"$OUT/replay.log"
```

Skip the low tables using their capacity, then decode all three layers of 256 rows per 1024-channel tile in the 21-cell panels. Ignore the final two paired high digits, the unused rows and the empty panels. The input SHA-256 values in [the result](../../results/qwen-translations/qwen.csv) cover the public request, the 513-entry SiLU table and the complete compressed gate section including padding. The comparison checks every original gate code, signed up, low residue, carry and translated activation. Product arithmetic is signed 64-bit. Columns g82 through g2048 count absolute magnitudes at least the indicated value. Negative and positive counts use the asymmetric interval [−2032,2032). The [theory](../../../../research/intents/I0271-qwen-translations.md) gives the translation.
