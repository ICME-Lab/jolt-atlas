# Shared qa in G and A

For the later masked lookup and grouped opening runs see [the smallness experiment](flashprove-smallness.md).

[Mac reference](src/bin/flashprove-ga.rs) · [CUDA check](research/ga.cu) ·
[output](results/flashprove-ga.log) · [fold test](results/flashprove-ga-fold.log)

## What is proved

A synthetic 128 by 128 signed integer matrix is packed into 43 rows per
column with stride 64. Both readers use the same Akita commitment.
The G fixture uses one full read and 64 length-two reads. A uses nine full
reads. The counts match [the published example](flashprove-bc.md).
The points and values are synthetic. Only the shared matrix is included.

After binding the matrix, derive the read points, commit U3 as interleaved
base limbs, then draw the ternary matrix using the two-bit decoding of
[FORMAT R6.7](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/FORMAT.md#L530).
Commit ZZ and BZ before chi. This mirrors the dependency in
[draw_matrix](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/tail_f.cuh#L376).
A fused scan that already needs Theta or chi at the first commitment would
violate this order. A later pass could still combine work with an opening.

Let Z[i,u] = ZZ[u,i] + 1024 ZZ[u,M+i] − 131072 and
L[j] = sum_u chi^u Theta[j,u]. Define P[i] = sum_u chi^u Z[i,u].
The [linear terms](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/prover/hiding/walk_calls.cuh#L82)
are specialized as follows.

- TIE sums P[i] times 2^(20 (i mod 3)) chi^(128 floor(i/3)), then subtracts
  the packed matrix contracted with chi^(128 row) L[j].
- READ q sums P over the specified interval against phi, then subtracts
  the corresponding U3 entries contracted with L.
- LP2 reconstructs the 32-bit multiplicities from BZ and subtracts 2 M tau.
  One plane counts low digits and the other counts high digits.

The local equation is LP2 + chi TIE + sum_q chi^(1+128(64+q)) READ_q
plus a random power test of the unused packed rows in each stride. The
first padding exponent is two. A nonzero padding polynomial has degree
at most 2689, sampled independently after commitments. Global allocation
of powers must follow the whole segment's claim count when integrated.
Rows outside the 128 strides are never queried in this fixture.

For each committed table V, accumulate its public coefficient vector W.
The common 16-bit domain is a convenience for the fixture. Sumcheck on
sum_V V(z) W(z) over the Boolean cube has individual degree two.
At each round send the constant and quadratic coefficients, deriving the
linear coefficient from the running sum. The verifier reconstructs W,
evaluates its multilinear extension and uses four native PCS openings at
one point. With uniform challenges, the additional round error is bounded
by 32/|E| per reader. This says nothing about the complete error budget.
The test uses SHA3 with local framing. The CUDA replay imports the public
challenges and tables from the Mac, regenerates the TIE coefficients and
checks all round coefficients and terminal values. It does not run the PCS.

LP2 alone cannot establish lookup membership, bitness or digit ranges.
A complete segment must also include both lookup joins, product tree
claims, remaining matrices, slot terms and index masks. Public terminal
evaluations and round messages may leak witness information. Adding a
mask row to W alone gives no hiding argument. The example does not bind
inference, a weight table or FlashProve proof bytes. No speed or accuracy
comparison follows from these checks.

## Fold obstruction and an alternative

At full qa geometry write V[b,h] for a projected partial for polynomial b
and block h. Suppose the only retained data per block are Y[:,h] = R V[:,h]
with the same matrix R for all h. Recovery of the desired scalar for every V
requires lambda[:,h] in the row space of R for every h. Indeed a direction
in ker R at just one block must annihilate the target. Conversely, expressing
each lambda in that row space gives a recovery formula. Thus rank(lambda)
is the minimum number of retained mixtures in this model.

In [both full-size synthetic inputs](../flashprove_akita_qa.cpp) the first
three columns already give a nonzero determinant over Ext2 for both C3
(3 by 64) and C0 (3 by 512). The perturbation (r,−1,0) leaves the mixture
(1,r,r²) unchanged but changes the target at every tested block. These
are field partials. This is no forgery against the native Akita verifier.

A viable research direction is to retain the polynomial index as part of
the block address until the projected relation has been checked. For C3
this means 192 public coefficients per reader. A verifier could evaluate
the multilinear extension of this table directly by zero extending to 256
entries and taking an equality-weighted dot product. Another possibility
is a two-round sumcheck over the padded polynomial index before mixing.
The resulting challenge must be compatible with Akita's fold and the
commitment binding argument. Neither approach has been proved secure.
In particular the affine and tensor paths in Akita's
relation/evaluation_trace.rs assume a factored block point. A change
limited to a scalar after a fixed precombination cannot implement C3.

## Reproduce

Use the [patched Akita checkout](README.md) and the FlashProve revision
linked above. The binary files contain synthetic witness data only.

```sh
mkdir -p /tmp/ga
cargo +1.99.1 run --release --bin flashprove-ga -- /tmp/ga
cp research/ga.cu /tmp/ga/
cp /path/to/akita-cuda/fp64.cuh /tmp/ga/
(cd /tmp/ga && python3 /path/to/research/ga-kernels.py /path/to/FlashProve)
```

On an A40 in the directory with the two binaries and three CUDA sources run
`nvcc -std=c++17 -O3 -arch=sm_86 ga.cu -o ga && ./ga`.
The Python adapter changes the extension width and arithmetic of the pinned
tail_gam header in the scratch directory. The upstream tree stays clean.
The separate C++ fold test has build instructions in its first two lines.
