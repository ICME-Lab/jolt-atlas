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

## Triangular bounds

Use the same environment, inputs and assertion settings. The second calculation is an independent cross-check of the favorable tree count.

```sh
c++ -std=c++20 -O3 -Wall -Wextra -Werror -shared -fPIC triangular.cpp -o "$OUT/triangle.so"
python3 -B triangular.py "$BASE" "$OUT/triangle.so" "$OUT" > "$OUT/triangle.log"
c++ -std=c++20 -O3 -Wall -Wextra -Werror -shared -fPIC dp.cpp -o "$OUT/dp.so"
python3 -B dp.py "$BASE" "$OUT/dp.so" "$OUT"
```

[triangular.cpp](triangular.cpp) uses prefix differences to compute ΣH(d−c) exactly, where H(x)=x(x−1)/2. The plain and mean variants use original keys or the integer mean subtracted from each KV head. The offset c is the shifted maximum minus the cutoff. Count only c in [0,2³⁰) with B·H(−A)+2⁶⁰−1<P. The free reference picks the best integer center by F1890 without charging a lift, norm, bitmap, row test or transmission cost. All accepted blocks were checked key by key for their true zero weights. The [per-head file](../../results/moment-tail/bounds.csv) includes the squared-norm maxima and the mixed-tree savings before ancillary costs.

The [allocation table](../../results/moment-tail/triangles.csv) uses a bitmap for every complete block of the indicated width. The prefix and thirds allocations always leave the first block explicit. With K other full blocks the former selects a contiguous initial run and the latter the largest ⌊rK/3⌋ that fits this run, 0≤r≤3. Shape zero is the mixed-width tree. At each leftmost remaining key take the largest passing aligned dyadic block or step forward by four explicit leaves. Every passing parent saves more than its children at three submitted words per block. Charge the full bitmap across all widths. A prefix needs a count up to the maximum possible K. The thirds rule needs two bits per row.

Columns capacity, raw, valid, rows and pairs count candidate positions, raw passes, admitted blocks, participating rows and covered pairs. For the two interval formats raw is the maximal run. On the tree raw is unused and zero. Source terms count 16-bit words. A selected block uses three submitted words and four range reads in place of B short words and 2B weighted reads. For the priced variants charge a two-digit check for c on every participating row. On every used query head bound all query and key squared norms with the fewest 16-bit limbs fitting the maximum of each, using one virtual low digit. Charge the two norms separately even for repeated KV heads. The fixed Q10 operand width and the 24-bit checked public center keep the computed norms below 2⁵⁵. Charge one head flag, two 64-bit caps per used head and, for mean centering, 128 signed 24-bit values. The bitmap and these bits are public. No costs of proving the extra polynomial equations, mapping the arrays or final binary padding enter source_gain and fewer_reads.

[dp.cpp](dp.cpp) works bottom-up. Merge disjoint sums and squares, use the two nearest integers to the real vertex of the doubled margin, and minimize child versus parent cost. [dp.py](dp.py) uses the opposite channel order, compares all three-word costs to the first implementation and also allows a two-word charge, either freely or only if H(−1−c)≤2⁴⁸. All three columns are favorable cost bounds. These calculations do not exhibit an encoding of a free center.
