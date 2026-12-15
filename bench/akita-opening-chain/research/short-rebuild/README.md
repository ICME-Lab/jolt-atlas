# Four weighted rounds of a scalar product

[I0199](../../../../research/intents/I0199-short-rebuild.md) changes the dot after the draw. [F1292 through F1308](../../../../research/Akita/ShortRebuild.lean) give the accumulator bound, the exact modular correction, the selected endpoint equation, the required segment condition and the word counts. [O0052](../../../../research/observations/O0052-short-rebuild.md) describes the experiment.

## Reproduction

Use clang 19.1.7 with the NVPTX backend and a local copy of the [pinned header](../warp-grid/build.sh). In this directory run

```sh
d=$(mktemp -d)
python3 -B check.py "$d"
sh build.sh "$d"
```

Place the resulting grid.ptx, cuda_api.py, driver.py and arithmetic.py together on a Hopper machine with a recent driver. Run `python3 -B driver.py trial` with assertions enabled. Copy the local host.csv into trial. In this directory run `python3 -B summary.py <path-to-trial>`. The [device record](../../results/short-rebuild/device.json) pins the original binary hash, hardware and driver.

## Paths

A restored table after round two has N/4 extension elements and one after round three has N/8. Every path writes the fourth table of N/16 elements. A separate scan reads the third table for the weighted endpoint and curvature. A fused pass computes these while producing that table. The prior claim determines the other endpoint needed for the difference. A length-k dot uses k pairs of short inputs, giving one result in each of the two output columns.

| Path | Grid | Second table | Third table | Fourth message | Last pass | Main array bytes |
|---|---:|---|---|---|---|---:|
| keep | 2 | wide dot | fold | scan | fold | 19N |
| fast | 2 | limb dot | fold | scan | fold | 19N |
| joint | 2 | limb dot | fold | fused | fold | 17N |
| replay | 2 | omitted | limb dot | fused | fold | 11N |
| four | 3 | omitted | two wide dots and fold | scan | fold | 11N |
| short | 3 | omitted | limb dot | scan | fold | 11N |
| fused | 3 | omitted | limb dot | fused | fold | 9N |
| twice | 3 | omitted | omitted | limb dot | longer limb dot | 7N |

For the replay case the length-four dot and third message are produced together and the fold result discarded. The last path uses the length-eight dot once for the message and the length-sixteen dot after the fourth draw.

The [eight small checks](../../results/short-rebuild/host.csv) hash the full seven message fields from independent literal folds. The [same hashes](../../results/short-rebuild/checks.csv) are required on device. The larger cases compare every output field with the keep path and compare the selected endpoint and curvature with computations at both endpoints. The fourth table has two planes of 256 elements per 8,192 input words. The timing excludes differential checks.

[The CUDA events](../../results/short-rebuild/samples.csv) measure sixteen complete balanced orders per shape, with the two grid kernels and all subsequent reductions. The event markers bracket five possible stages including unused stages. [The shape medians](../../results/short-rebuild/medians.csv) and [weighted sums](../../results/short-rebuild/mix.csv) use the same eleven-tree mix as [I0198](../warp-grid/README.md). Main array traffic counts words once per logical pass and excludes weights, caches, test buffers and repeated physical transactions. The summary gives partial reductions separately. The storage estimate assumes distinct live destinations, no buffer reuse and no test allocations. The profiling harness deliberately keeps all four tables to check results.

The inputs are synthetic and the draws are fixed. The tests check the fields used by the transcript. Generating the draws, setting up the weights, producing the original range words, and the remaining proof work are outside the timing interval.
