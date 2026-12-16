# Gate placement on synthetic keys

From here with Python 3.12 and NumPy 2.5.5 run

```sh
mkdir -p ../../results/innovation-paths
python3 -B paths_compare.py ../../results/innovation-paths
```

The program runs [the earlier path generator](../carry-paths/paths.py) in a temporary directory. It needs no checkpoint. The post rows round after applying the gate and pre rows round before applying it, with the integer refinement appended. Both divide the final read by the refinement. The reference retains the integer inputs and clock with double arithmetic. Each code column gives a maximum absolute value except for counts. The nonzero count tests the written scalar, changes compares to the rounded reference read at matching precision, and ties counts signed update ties. The stored prefix uses weight p before the window shift. The bound is the square root of the accumulated discounted drive error charge. Violation is the largest positive floating excess above the instantaneous bound, checked with tolerance 1e-8.

See [the observations](../../../../research/observations/O0141-innovation-paths.md).
