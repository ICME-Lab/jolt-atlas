# Constant-prime recurrent reads

Run here with Python, NumPy and the existing [clock records](../../results/retention-energy/heads.csv).

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B scan.py
```

[scan.py](scan.py) uses fixed seeds 406270 through 406273. Within each speed half and varied share coordinate keys and drives. Weak and hard use one repeated coordinate. Read the integer record by role, gain, gate pattern and speed. The reference is a floating-point recurrence with the same expiration schedule, no innovation rounding and the original gate. Pool RMS by the square root of the mean squared RMS for equal site counts. A code has a high correction when its centered signed low is insufficient.

The integer replay stores each exponent separately, checks its accumulator bounds and recomputes selected coordinates from their individual writes with Python integers. It checks the prime remainders by clipping the high digit to 47557 before computing the virtual low. The summary search tries every possible equal contiguous alphabet up to 65536 for the four qualifying primes through the first success.

See [I0482](../../../../research/intents/I0482-prime-innovation.md), [O0196](../../../../research/observations/O0196-prime-innovation.md) and [PrimeInnovation](../../../../research/Akita/PrimeInnovation.lean). Use `lake build` and `#print axioms` in research.
