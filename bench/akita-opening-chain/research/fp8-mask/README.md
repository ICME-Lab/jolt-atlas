# Public radix-32 E4M3 envelopes

Run from the repository root with Python 3 and NumPy.

```sh
python3 -B bench/akita-opening-chain/research/fp8-mask/screen.py
```

The script writes four CSV files to [the results folder](../../results/fp8-mask/). See [I0402](../../../../research/intents/I0402-fp8-mask.md) for the digit and sign conventions and [O0133](../../../../research/observations/O0133-fp8-mask.md) for the two experiments. Neither model data nor sampling is used.

- The alphabet contains positive magnitudes and zero. The support calculation checks both signs by taking absolute values. Each input digit is in [−16,15], except for digit 12 in [−8,7] and the zero padding.
- To decode a column name ending in 1eK, divide the integer by 10^K. All bounds are rounded upward. The exponential base is 1+1/r_den. A zero denominator flags a degree that is always within the cap.
- Logarithms choose one rational exponential base. Integer powers check the bound at that base, so no optimality or accuracy of the floating-point search is required. The variance bounds use rational arithmetic. The input to the final union bound uses the internal bounds before decimal display.
- Check Lean from the research directory with `lake build`. The script leaves the separately recorded [axiom log](../../results/fp8-mask/axioms.log) intact.
