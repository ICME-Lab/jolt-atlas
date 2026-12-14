---
id: I0117
from: [I0001, I0073, I0094, I0098, I0102, I0103, I0104, I0115, I0116, F0274, F0280, F0399, F0402, F0403]
keywords: [low-digit projection, linear terms, range checks, sumcheck, histogram moments, Metal]
---

# Can we reduce linear terms for three low-digit tables to 1,024 values up front?

Apply the same operation as [early weight reduction](I0103-aligned.md) to digits that vary by request. [zkInf](https://arxiv.org/abs/2612.11503) discusses the cost of evaluation tables built after sampling challenges, distinguishing when elements are generated from how they are reused. Among [existing techniques](I0104-prior-work.md), [round 3 aggregation](I0102-moments.md) remains in use for range checks. We ask whether a second purpose requires expanding and processing the same digits again.

## Terms to retain

Write one digit table as D[u,k], with 16,384 rows u and 1,024 columns k. After obtaining the challenges and just before starting sumcheck over columns, the numerical term excluding the additional vocabulary winner term takes this form.

```
Σᵤₖ D[u,k] (a[k] L[u] + b[u] + q[u] D[u,k])
```

In the 7-table version top-digit rows have b=q=γ and x(x+1)=0 need not hold after arbitrary column interpolation. In the 6-table version a separate check covers top digits. Here b is identically zero and we can check that every row with nonzero q has all raw data zero. Then for the first 10 axes the numerical term is the inner product of S[k]=Σᵤ L[u] D[u,k] and a[k]. Forming S first commutes with column interpolation depending on future challenges.

Obtain S by reordering products while building the four-digit histograms for rounds 1 and 2. Reconstruct the same 4×4 coefficient matrix from S and fold S itself alongside a in rounds 3–10. Once all columns are fixed, q and D mix along rows. Return to the original table and q checks there. Retain winner selection, range checks and Akita partial evaluations.

## Cost

For rounds 3–10 of one table the number of numerical term pairs drops from 16,384×(128+64+…+1) to 128+64+…+1. Include initial column aggregation, storage of 1,024 extension-field elements, remaining GPU range checks and table rereads in the comparison. Compare the round-3-only moment method against direct evaluation in all rounds using actual challenges and messages.

## Conditions and results

[Lean F0406–F0415](../Akita/LowProjection.lean) prove agreement of projections before and after column folding and reconstruction of the 4×4 coefficients and 3 points. Counterexamples cover retaining binary top digits and mixing rows after columns. Across 3 tables we eliminate 12,532,995 numerical term pairs and store S in 49,152 bytes. Tables with ineligible rows or offsets use the original procedure.

We collected [phase timings](../../bench/akita-opening-chain/results/qwen3-fold/low-phases.csv), [round timings](../../bench/akita-opening-chain/results/qwen3-fold/low-rounds.csv) and [GPU measurements](../../bench/akita-opening-chain/results/qwen3-fold/low-grids.csv) in 16 processes on the same M3 Pro. Each process handled two requests, Japanese then English. Each method appeared once in each execution position. The table shows median post-registration times over 4 runs from digit loading through proof file output, excluding trace generation, registration and independent verification. Memory is process peak memory footprint including both requests and registration.

| Method with 6 tables | Japanese ms | English ms | Peak B |
| --- | ---: | ---: | ---: |
| Original checks | 6,638.808 | 6,538.605 | 1,576,612,800 |
| Reduce numerical terms first | 6,182.316 | 6,088.263 | 1,583,379,360 |
| Also evaluate ranges directly in Metal | 4,420.510 | 4,329.179 | 1,586,115,424 |
| Also aggregate round 3 by frequency | 4,407.514 | 4,309.838 | 1,583,166,336 |

Across 8 cases each before and after, the initial D scan fell from 222.248 to 99.785 ms and all D messages from 2,238.274 to 133.786 ms. In round 3 the per-table GPU median was 12.718 ms directly and 6.022 ms with frequencies. Much of the difference came from moving dense range checks to the GPU. H still took 2,995.929 ms. These results establish no peak reduction or extrapolation to other machines.

All 32 measured cases produced the original proof. Separately, across two standalone requests and both sides of a joint pair, we checked 12 coefficient matrices and histograms, 288 numerical coefficients and 768 range samples over 96 table rounds. We also checked round 3 against direct evaluation. All 4 deliveries passed the unchanged independent verifier. The Japanese proof was identical at depths 2 and 10 as well.
