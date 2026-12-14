---
id: I0097
from: [I0036, I0053, I0055, I0056, I0086, I0089, I0096, F0181, F0238]
keywords: [fixed weights, bit planes, subset sums, Akita handles, row contraction]
---

# How much fixed-weight contraction for fresh row challenges can move to registration?

Split the weights in each row into signed eight-bit low digits and sparse high digits. Stack the low-digit bits for several rows in the same column vertically to precompute addresses selecting rows to sum. Once the challenges arrive, build partial sums of row coefficients and use them across all layers and the vocabulary. Correct high digits by position and coefficient.

Akita must receive exactly the registered weights. Account for files, reconstruction of actual values, opening handles and contraction along the other axis for vocabulary groups containing input IDs. Cheaper partial sum construction need not reduce total reads.

In the [actual data counts](../../bench/akita-opening-chain/results/qwen3-fold/weight-keys.csv), 586,288 of 595,984,384 values require correction, including the vocabulary shared between input and output. With three bytes for position and one for the high digit, all addresses and corrections take 598,329,536 bytes. There are 592,785,781 nonzero bit-plane addresses, leaving little benefit from skipping empty partial sums.

See the [fixed address conditions](../Akita/FixedKeys.lean). Split 1,024 rows into groups of eight and look up the sum of the relevant row coefficients for each of eight bit planes. The 256 partial sums for each of 128 groups take 512 KiB in total per challenge. The eighth bit needs a negative coefficient and the final sum must include 256 times the high digit. Omitting corrections changes the weights.

## Connecting to actual openings

The [conversion](../../bench/akita-opening-chain/research/qwen-fold/keys.py) verified all values by inverting the transformation. The [proof generation reads](../../bench/akita-opening-chain/research/qwen-fold/rows.rs) restored the original orientation of the low eight-row addresses to produce signed 16-bit inputs for Akita. We processed Japanese first, then reused handles retained for the same 38 registered groups for English. New weight commitments dropped from 38 to 0. Row challenges and seven online tables change with each request. Each still needs row contraction and a fresh Akita Fold. Only selected tiles undergo inverse transformation for input lookups.

File reads total 598,329,536 bytes per request, compared with 1,191,968,768 bytes for raw signed 16-bit values excluding padding. Keeping masks separately alongside the opening handles’ 16-bit sequences requires space for both. Inference still reads weights too. These figures do not imply a halving of total stored weights.

In the [GPU comparison](I0100-limbs.md), even using the same one-byte low digits, per-limb integer multiply-adds took less time than partial sum lookups.
