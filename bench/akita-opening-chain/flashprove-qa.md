# FlashProve qa on Akita

The [experiment](src/bin/flashprove-qa.rs) isolates the packed matrix term of
[TIE in FlashProve 11.1](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L1285).
Use the Akita checkout in [the experiment setup](README.md). The run used the
local patched fp64 checkout based on b2a2506e0f3b4f86321106d253c4a8521c434e99.
It calls the batched PCS API without modifying Akita.

```sh
cargo +1.99.1 run --release --bin flashprove-qa
cargo +1.99.1 run --release --bin flashprove-qa -- --plan-full
```

## B — an opening against a reused commitment

Each of three dense polynomials contains 512 columns. Rows occupy the low
index bits. The small test fills all 128 rows. Given a commitment, two
synthetic segment identifiers derive separate ternary coefficients and chi.
For x = chi^128 the public target is the sum of x^i L[b,j] M[b,i,j] over
polynomial b, row i and column j. The oracle computes it directly by Horner
evaluation. In FlashProve the term contributes to a masked aggregate.
Revealing it separately changes the statement and can leak information.

The prover contracts rows first. Each row factor (1,a) becomes
(1+a) times (1-r,r) for r = a/(1+a), a = x^(2^k). The product of the
scales is retained. Nine quadratic rounds reduce the three column inner
products together. Each round transmits the constant and leading coefficient.
The verifier reconstructs the missing coefficient from the running sum.
Three evaluations at one point then go to the standard Lagrange opening.
The verifier uses the public commitment, target, identifier and proof.
It never reads the matrix. Each segment has an independent PCS proof.

The negative tests change the segment, target, a round, the opening bytes,
and a pair of evaluations. The pair changes by (L1,-L0) at the terminal
point. This preserves the final scalar equation yet fails PCS verification.
SHA3 framing and synthetic challenges are for this component test only.

## C — when a change to block weights can suffice

Let R be padded rows and W = D P be coefficients per block. For W dividing
R, write i = l + D p + W s. The three factors are x^l, x^(D p) and
x^(W s) L[b,j]. Only the last depends on the column. If W exceeds R and
spans m = W/R columns, the desired coefficient at column j = m h + t
contains L[b,m h+t]. With a common within-block factor, every two-by-two
minor across h and t must vanish. One nonzero minor rules that out.

A hybrid first runs log2(m) low-column rounds, capped at nine. Their
challenges z give a common within-block factor eq(z,t) x^i and leave
block weights sum_t eq(z,t) L[b,m h+t]. The test independently recomputes
this contraction and compares it to the intermediate sumcheck target.
It checks a scalar identity. It does not prove a modified Akita fold.

A root accepting those vectors must bind them to the public transcript,
allow different block weights per polynomial, and replace verifier paths
that assume a factored block point. Recheck the opening consistency and
soundness arguments before using that change. The recursive suffix can
stay unchanged only if its incoming statement and witness bounds still fit.

## Integration order

1. Authenticate the full 21,846 live rows and enforce the zero tail to
   32,768. Planning the layout alone gives no guarantee about padding.
2. Bind both reads of qa to the same commitment and the actual feed-forward
   and attention transcript. Include U3, ZZ, BZ and masked scalar terms.
3. Compare complete segment costs with identical integer outputs, disclosure
   assumptions and error budgets. Report the shared weight chain separately.

## Observations

[Akita output](results/flashprove-qa.log) shows W = 16,384 in the small
proof, so the hybrid retains seven rounds. At full dimensions the validated
dense schedule picks D = 2,048 and P = 128. Each block covers eight padded
columns. The [host check](../flashprove_akita_qa.cpp) reshapes each 512-entry
column vector into 64 by 8 and computes its rank over Ext2. All six synthetic
instances had rank eight. A sum of separable within-block and block vectors
needs at least eight terms in those instances. After three column rounds,
the scalar contraction with the new block vector matched the sumcheck target
in [both cases](../runs/flashprove-akita-qa.txt). This tests no new PCS code.
The full-size zero tail is assumed in that calculation.

The three rounds still require scanning and projecting the source matrix.
Measure that pass separately from the six short rounds it replaces. Choosing
a different root geometry with W dividing R may remove all column rounds
at the cost of more blocks. Compare the resulting witness and verifier work.
