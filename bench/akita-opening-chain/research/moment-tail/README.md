# Marked Q10 and block bounds

This is an integer screen for [I0277](../../../../research/intents/I0277-marked-maximum.md) and [I0278](../../../../research/intents/I0278-moment-tail.md). It uses the real Q10 score inputs. No model forward, Akita commitment, GPU timing or inference proof is necessary. Use the five archived inputs in [sources.sha256](../../results/moment-tail/sources.sha256) under BASE. The [original reader](../attention/measure.py) decodes the hints, applies the registered Q/K gains and integer rotations, and checks a binary64 accumulation bound before using matrix multiplication. Python needs NumPy. Keep assertions on.

```sh
mkdir -p "$OUT"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
c++ -std=c++20 -O3 -Wall -Wextra -Werror -shared -fPIC screen.cpp -o "$OUT/moment.so"
python3 -B replay.py "$BASE" "$OUT/moment.so" "$OUT" > "$OUT/run.log"
```

For every allowed pair, reconstruct the anchored gap from the offset above the diagonal. Choose the first winning key, represent its gap with quotient 1 and remainder −65536 and use ordinary division elsewhere. Compare each recovered exponential bin with the original gap divided by 2²⁰. Require one mark and zero marked sum. Also compare against the previous [quotient results](../../results/attention/quotient.csv).

For the square test let T=63·2²⁰ and d=D−T. Use complete aligned contiguous key blocks of width B within the causal prefix. Keep incomplete blocks explicit. The columns of [summary.csv](../../results/moment-tail/summary.csv) include the following counts.

- all_zero counts blocks with every d≥0.
- optimum uses S≥0 and S²≥(B−1)Σd² including all-zero d. It allows a free real center.
- grid uses c=(2 or 3)·2ᵉ for e=18,…,28 and 2³⁰ with Σ(d−c)²≤c².
- uniform additionally requires B·(2A+T+c)²+2ᵏ−1<P where k is the bit length of c². The per-head A comes from the true maximum squared norms of Q and K.
- row_cap uses B·(|m−T−c|+A)²+2ᵏ−1<P with the actual row maximum m. An actual proof must certify this bound.
- uniform_words counts the fewest 16-bit range occurrences among the qualifying grid centers for each uniform block. One low digit can be virtual.
- best_head chooses one center per head from the nine candidates beginning at 2²⁵ and ending at 2²⁹ with the uniform bound. The selected value appears in blocks.csv.

The grid may change per block except in best_head. All intermediate products for the screening comparisons are signed 128-bit integers. The square controls predate the triangular test. A count of possible covers gives no estimate of the total time.
