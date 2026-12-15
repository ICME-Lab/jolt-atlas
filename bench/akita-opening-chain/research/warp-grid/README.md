# Three rounds on prepared 16-bit leaves

[I0198](../../../../research/intents/I0198-warp-grid.md) keeps the two original endpoints. [F1275–F1291](../../../../research/Akita/WarpGrid.lean) describe the three messages, signed bounds and recovery on tiles of eight adjacent pairs. At the wire the first round sends its curvature, the next two send a difference and a curvature apiece. The input is a contiguous vector of words of length N, split into 1, 2 or 4 equal runs with known shifts. The output has two planes of 512 extension elements per tile block. The fastest bit is the within-pair bit. The three coordinates processed next are the low address bits of the pairs.

Use a local copy of the grouped Akita header identified by the [build script](build.sh). Set `AKITA_GPU` to the absolute path of its directory if needed. The PTX build uses clang with the NVPTX backend and no CUDA toolkit, targeting sm_90. Run the following in this directory with a fresh temporary directory. The original compiler was Homebrew clang 19.1.7 on arm64 macOS. Python 3.10 or newer suffices.

```sh
d=$(mktemp -d)
python3 -B check.py "$d"
sh build.sh "$d"
cp driver.py arithmetic.py "$d"
```

On a CUDA machine place those two Python files and `grid.ptx` together and run `python3 -B driver.py trial` from there. Keep assertions enabled. For analysis place the device CSV files, device.json and the local host.csv in one directory. Run `python3 -B summary.py <directory>` to regenerate the two summary files. See the [pinned device and PTX digest](../../results/warp-grid/device.json), [host checks](../../results/warp-grid/host.csv) and [device checks](../../results/warp-grid/checks.csv).

## Controls

- `keep` computes the two-round nine-term grid per eight words, restores two rounds and accumulates one endpoint and the curvature of the third round in the same kernel, then folds the stored N/4 extension elements once. The selected endpoint always suffices, including when the old coordinate is zero.
- `replay` uses the same messages with no intermediate table. It recomputes both dots when forming the final table.
- `four` distributes the two faces, the high difference and the cross-face terms across four lanes. Each has nine accumulators. Five results of the fourth lane are unused.
- `warp` uses all but one lane for the 31 terms and exchanges packed pairs and differences by shuffles.

One CTA processes 8,192 words. All variants use a split equality weight and a separate kernel to add the CTA contributions at each shift. The latter is timed. Each variant starts and finishes at the same addresses in its own turn. The timed trials use an eight-block balanced order. Each block runs every variant once. `total_us` includes the intermediate event markers. Component medians need not sum to a total median.

[Arithmetic checks](arithmetic.py) evaluate ordinary field folds independently for eight small cases. On larger arrays the program constructs both third endpoints in separate calls, compares the two grids at all 31 entries per shift, compares the five recovered messages and checks every restored field on device. Hashes in host.csv cover the five fields and restored table. Hashes in checks.csv cover only the five fields. The first failed trial used the wrong stride between CTAs in the warp version. A literal calculation over overlapping blocks reproduced the failure. The corrected test covers block addresses. Only corrected timings are included.

## Interpretation

The [measured samples](../../results/warp-grid/samples.csv) use prepared deterministic inputs. Each trial preassigns all challenges and equality factors. No kernel uses a future challenge to form an earlier message. Real proving must serialize three transcript decisions, and in the two-round controls the third message requires another GPU stage. This experiment omits hashing, CPU decisions, uploads, trace production, upper tree levels, the rest of the proof and verification.

[The timing summary](../../results/warp-grid/medians.csv) reports microseconds in the timed region. [The shape mix](../../results/warp-grid/mix.csv) adds those medians for six (27,2) trees and one each at (22,4), (23,4), (24,4), (27,4) and (28,1). This is an estimate. All cases are synthetic. The [resource table](../../results/warp-grid/resources.csv) reports occupancy limits returned by the CUDA driver.

Byte counts are logical scans. For each array count one read of each required input per pass, one write per stored element and another read if consumed. Exclude weights, repeated loads by individual lanes, cache effects, indices, small final coefficient arrays and test-only buffers. Four lanes may request the same input twice and a warp four times. Both can map multiple requests to the same sector. Actual memory traffic requires hardware counters. All implementations allocate the reference buffers in the differential test. The extra table column gives a removable allocation in an isolated implementation. It does not measure peak memory in this program or the proof.
