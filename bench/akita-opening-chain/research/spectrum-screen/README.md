# Joint frequency costs

For [I0375](../../../../research/intents/I0375-spectrum-screen.md), run from this directory with Python 3.11 or newer, NumPy and a C++20 compiler. Use the [traceplan executable](../packed-trace/README.md) and the nine Q10 inputs identified by [these digests](../../results/plateau-plans/sources.sha256). The eight [typed histograms](../../results/causal-maverick/all/h100) are already in the repository.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=67108864
mkdir -p "$SCRATCH" ../../results/spectrum-screen
c++ -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared ../plateau-plans/check.cpp -o "$SCRATCH/check.so"
python3 -Bu screen.py "$INPUTS" "$TRACEPLAN" "$SCRATCH/check.so" ../../results/spectrum-screen
python3 -B audit.py
```

The audit alone uses the archived data and the standard library. It reconstructs all typed vector frequencies and arm sizes using direct integer bit interleaving. It also checks catalog arithmetic and the reported Q10 shape totals. Regenerating the Q10 histograms requires the full input set.

## Coordinates

The public layouts are in dictionary order. On a linear segment take the group index offset by half the radix. A group of size r at index i uses the consecutive positions ri+j in near mode and i+n j in far mode for n groups. Split the segment every r times the code capacity. Treat an incomplete final group as a separate scalar chart. For a one-group progression use the public positions directly. The three nonlinear cases are as follows.

- The middle of the SiLU table stores the input coordinate and signed label.
- Positive residuals store the base residual and the label. With r=16 the base is known to be zero.
- Fine input bins store the base index before the factor 16 and the label. Consecutive arms stop at width eight so they never cross a label boundary.

Use one class per vector of counts in a chart. The first arm has the low interleaved bit. Encode the number of positive ranks plus one and then every positive rank gap and group count with Elias gamma. Infer the zero count class from chart size. Round only the whole spectrum up to bytes. The policies are public fixed layouts without per-request policy bytes. For each chart the number of chunks is the sum of the population counts of all class sizes, including the unused class. Each affine arm of each chunk adds one interval term. This proxy excludes evaluation of the ordinary public dictionary, which can include nonlinear labels.

## Comparisons

[arms.csv](../../results/spectrum-screen/arms.csv) and [policy.csv](../../results/spectrum-screen/policy.csv) define the typed candidates and selections. Determine a non-dominated frontier under the 393,216-word cap on layer 0. Minimize bits then terms for metadata, or terms then bits for terms. Freeze both results for layer 1. For fixed near policies use the stated width wherever supported and one otherwise.

[joint.csv](../../results/spectrum-screen/joint.csv) prices one paired depth-28 product per client. [qwen.csv](../../results/spectrum-screen/qwen.csv) prices a separate Q10 residual product with the old pair grid. Width 16 retains the same 20-bit residuals for the coordinate comparison. It is a hypothetical wider source, separate from the width-16 map in I0293. The full planes in this file allow the mass of all causal pairs. One-plane control refers to the plane for counts plus all the pair planes. [catalog.csv](../../results/spectrum-screen/catalog.csv) retains signed 16-bit plans for groups of 24 typed clients and width-10 plans for a single Q10 case. Existing matching catalog rows of I0293 are reused.

All byte subtotals omit the terminal reduction, marker linkage, local equations, setup, transport and openings. They include the spectrum but no additional public layout choices. The script produces no proof and performs no timing.
