# Rounding comparisons with signed Akita source words

Use Python 3.11 or newer and the [traceplan executable](../packed-trace/README.md) for [I0357](../../../../research/intents/I0357-round-frontier.md). From this directory run

```sh
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
python3 -B price.py "$TRACEPLAN" > ../../results/round-frontier/run.log
python3 -B audit.py > ../../results/round-frontier/audit.log
```

The standalone audit uses the archived files. Source hashes are relative to [results](../../results/). The screen reuses signed catalog entries only at identical width, variable count and polynomial count. Other planner invocations use dimensions only. The calculation does not require a model download or a GPU.

- [caps.csv](../../results/round-frontier/caps.csv) uses [the original per-head maxima](../attention/measure.py) and [the high-byte addresses](../causal-maverick/attention.cu) at 99407 through 99662. The clipped rows contain bounds. The Q10 rows contain actual maxima or the corresponding minimum table lengths.
- [cases.csv](../../results/round-frontier/cases.csv) rounds the two capacities up independently. Q and C are public full-capacity shapes, prefixed p and wiki entries use the recorded Q10 samples, and A and B use the two archived clipped samples. Only full capacity is used in the C1 through C24 comparison.
- [layouts.csv](../../results/round-frontier/layouts.csv) uses words for early, late1 and late2, and bytes for data_B and padded_B. The three word counts correspond to distinct binding times. Real counts name the primary occurrence population, with both Boolean guards included for half slacks. For power these are channels only. For the lower accounts these are the number of channels. Scalar and fraction count live occurrence leaves including any list and address checks. The up field counts the stated live arithmetic at one point. There is no charge for inactive cells. List entries count once in the address product and twice for the two digit memberships.
- For r=1,2,3,4 bits per digit and g positions per key use B=2^(rg). Dense is the first g covering the entire population at one key. Sparse includes every smaller positive g. Anchor counts the binary source words for the correction, guard the binary positions authenticating both address alphabets. Count_cells combines all count positions. A zero value of max_product_degree means the scalar degree analysis does not cover that layout. The product_bits field is the floor of minus the base-two logarithm of the conditional squared bound for true roots.
- [selected.csv](../../results/round-frontier/selected.csv) minimizes raw source bytes separately for each candidate family, then upward products and g. The [catalog](../../results/round-frontier/catalog.csv) and [plans](../../results/round-frontier/plans.csv) cover a subset of those selections. Each distinct binding time has its own commitment and opening estimate. Recipient_B omits the application proof and any proof required to synthesize the common reads.

[O0129](../../../../research/observations/O0129-round-frontier.md) describes the main tradeoffs. These are separate cost measures under a fixed schedule. They are not runtimes.
