# Masks and twisted readings

[Question](../../../../research/intents/I0390-twisted-prices.md) · [Results](../../../../research/observations/O0131-twisted-prices.md)

Use Python 3 and NumPy. Supply the p54 directory with [registered weights](../qwen-fold/trace.py) and [these exact model, request and hints digests](../../results/plateau-plans/sources.sha256). From the repository root run

    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B bench/akita-opening-chain/research/twisted-prices/screen.py "$p54" "$out"

The script checks the 28-layer tile digest, decodes the residual updates with [the attention reader](../attention/measure.py) and reconstructs the two MLP inputs. q10.csv checks all rounded down outputs against the hints. No unrounded preimage or weight file is in the results. masks.csv uses modular Gaussian elimination and polynomial gcd on reversed columns. ranks.csv summarizes them. Aligned and contiguous feature controls use the first layer only. routes.csv verifies the [existing route array](../../results/maverick-routes/h100/checked.json) and counts groups before any cancellation. identity.csv uses NumPy default_rng seeded by S+d for the integer spot checks. All matrix products via binary64 are bounded by exact integer absolute sums.

## Cost conventions

Read [the four weight summaries](../../results/orbit-prices/inputs.csv). Use S in {128,256,512,1024} and all divisors d of h. shell.csv reports the first signed weight meeting the fixed-error criterion, including the restriction count and full support count. A blank entry means this bound is insufficient. For d>256 the pivot allowance covers every coefficient at these S. The d=1 line is the ordinary alphabet used by each independent selector.

In price.csv, g=n/S. ka or kc equal to one means an omitted stage. lag includes the prescribed coordinate. logical_B = other_B + z·octal counts a byte for each digit in [−4,3]. mean_sq sums expected energy over the recorded layers, rms takes its square root after dividing by layers times z. All other resource counts are per layer. shifts counts signed scalar contributions before possible cancellation. product and terminal count scalar multiplications by input coefficients on the d, r or one separate readings at each boundary. A known output or fast polynomial transforms might save some. image_count counts source blocks to image, independent of the image dimension. gram_B and gram_abs price only the optional complete I0388 table and its coefficient cap for a twist. No corresponding admission table was included for other methods. best.csv minimizes logical_B, breaking ties by shifts then product. There is no timing, cost of the first activation contraction or Akita planner run here.
