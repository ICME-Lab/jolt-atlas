---
id: I0162
from: [I0001, I0102, I0117, I0118, I0147, I0150, I0159, I0160, I0161, F0406, F0782, F0783, F0784, F0792, F0794, F0797, F0804, F0805, F0806, O0023, O0024]
keywords: [sumcheck, delayed binding, weighted Gram matrix, second moment, channel projection, signed accumulation, RMSNorm, quadratic form]
---

# Can one small quadratic form answer the first three rounds for both kinds of normalization?

[Dao et al. §5](https://cs.nyu.edu/~zd2131/papers/26-speeding-ccs.pdf#page=8) delay binding the first variables to their evaluation points by computing a small multivariate polynomial first. [I0102](I0102-moments.md) uses mixed moments on a digit alphabet. [I0160](I0160-channel-cut.md) handles linear terms without expanding the 96 affected planes. The two RMS energy checks remain quadratic. Their channels share a time weight within a given state or Q/K head. This gives a specific representation of the small polynomial for these inputs.

## Eight channels at a time

Let L be the channel count, 128 for a Q/K head or 1,024 for a residual state. Before the first three channel variables, form

    G[a,b] = Σᵢ wᵢ Σ_{0 ≤ g < L/8} x[i,8g+a] x[i,8g+b].

Here wᵢ may already be an extension element. Compute just one triangle of the symmetric 8 by 8 matrix. The inputs must include all high corrections. For a choice p replace each adjacent pair in both matrix axes by the linear combination with coefficients (1−p,p). The current energy contribution is the trace. Thus the trial values at 0 and 2, and the challenge itself, use the same bilinear contraction. This avoids replacing a square by the square of a time contraction. For every linear term use F0792 independently. Sum contributions before drawing each original challenge. Include all unchanged terms.

After the third challenge use the eight equality weights to read every original block, restoring L/8 individual channel values per row for each plane. Keep the old code for the remaining rounds. At one extreme, restoring after one round retains too many extension elements. At the other, an L by L matrix costs quadratic work per row and loses the per-time data needed by the next part of the proof. The comparison should include both the first three rounds and the return to ordinary reads.

## Why this width?

With |x| < 2²³ the inner sum of at most 128 products fits below 2⁵³ in magnitude. Each of two canonical weight coordinates lies below 2⁶⁴. Summing over at most 1,024 rows therefore stays strictly below 2¹²⁷, including negative inputs. No off-diagonal term should be doubled inside that signed accumulator. Sum heads in the field, after reducing each plane. Four entries per block give a weaker 2¹²⁸ estimate on the residual width. A simple extrapolated grid for the three variables has 27 cells compared with 36 triangular coefficients, but differences may grow before multiplication. Test the signed bound as part of the design.

Account for the changed scans, the signed 64- and 128-bit products, the size of the first stored table, every phase time and the same independent opening. No short representation is presumed after a random evaluation. The experiment makes no change to challenge entropy or statement.

## Result

[EnergyWindow](../Akita/EnergyWindow.lean) proves the contraction, trace, linear term, restoration, signed bounds and logical sizes. [The implementation](../../bench/akita-opening-chain/research/qwen-fold/energy.inc) takes the same three random challenges as before. It uses the upper triangle for squares and the whole matrix for linear terms. [O0026](../observations/O0026-energy-window.md) compares the two inclusive phases, the entire request and materialized tables. The [controls](../../bench/akita-opening-chain/results/energy-window/tests.log) exercise the largest signed inputs and the older dense equations as well as random points. These checks address the finite-width method and cost. The original proof assumptions are unchanged.

[A later use across time](../observations/O0233-lane-gram.md) resolves a small physical Gram before restoring extension elements. It preserves all five wire frames even when the energy rows are mixed with a signed projection.
