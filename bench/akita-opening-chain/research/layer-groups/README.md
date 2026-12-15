# Layer grouping screen

Use the [pinned Akita checkout](../single-root/README.md) and Rust 1.99.1. From this directory run the following, with absolute paths for the checkout and a new scratch directory. Use a copy of the result directory for comparisons if preserving a previous run.

```sh
bash run.sh "$AKITA" "$SCRATCH"
python3 -B audit.py ../../results/layer-groups
```

For each of eight divisors k of 24, a group contains k pairs of layers. The last group also holds the head. For a polynomial of length 2ⁿ take 1,024 rows and 2ⁿ⁻¹⁰ columns. Recreate counts from the individual pieces of the weight manifest and pass the resulting polynomial counts to Akita. The number of gate and up pieces per repeat is called blocks in choices.csv. It differs from the number of live PCS blocks.

The planner uses the W13 profile with the opening basis parameter fixed to 3. The base and head rows are standalone calls. For all, repeat the frozen base commitment profile before the final group. Validate, serialize, reload and resolve every catalog. The geometry field gives the first and last groups, or just the last if there is only one. Each entry carries the polynomial count, ring dimension, challenge subring dimension, positions per block, live blocks, inner digits, inner log basis, matrix rows and the counts of coefficients of magnitude one and two. Earlier groups have the same frozen profile. The coefficient bound assumes a source digit of magnitude at most 4,095 for single digits and uses a conservative magnitude of 127 for each digit of the two-digit row. Each group has its own Fold response.

The per-slot estimate includes the Akita planner payload, individual model values, an anchor, three samples per round and 23 peer hashes at every binding. It excludes registration and the trusted local reads. For the deferred variant keep one peer-hash row to bind a prior checkpoint and charge two evaluation samples per round. The separate trace_rounds_B column prices a possible local continuation of ten degree-three and ten degree-ten rounds. It omits all local openings. The sum of peak natural weights, raw products and initial projections describes a candidate allocation. Other schedules can release or regenerate weights.
