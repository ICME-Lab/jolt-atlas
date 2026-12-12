# FlashProve linear claims and Akita root choices

Keep B with the existing dense root as the control. Compare C3 at the same
geometry first. A change to C0 affects commitment and recursive costs as well
as the opening. None of the C variants has a validated proof here.

## What crosses the PCS boundary

The [source layout](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/full-size/config/layout.txt)
describes a 48-layer example with twelve groups of four. The [array inventory](results/flashprove-arrays.csv)
uses one-based file positions as reader and owner IDs. It records raw
rectangles before oracle encoding. The reader's xbI or xbL can name the
owner's xbO. The script checks coverage without overlap and reproduces every
U3 length from the read multiplicities in the format. Array order here is
storage order, so use protocol order for first_mu and U3 offsets.

| Segment | count | matrices incl. reused | reads | U3 entries | Q | new packed cells per segment |
|---|---:|---:|---:|---:|---:|---:|
| [G initial](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L56) | 1 | 9 | 184 | 407626 | 32005120 | 485035896 |
| G later | 11 | 9 | 183 | 407226 | 32004992 | 476297496 |
| [A](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-3-attention-segment.md#L90) | 12 | 5 | 80 | 60640 | 14166016 | 175052344 |
| [H](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-4-output-head.md#L110) | 1 | 8 | 93 | 61680 | 24653440 | 428572421 |

[Totals](results/flashprove-segments.csv) give 152 distinct packed matrices
and 176 TIE contributions across 3,250 reads. The 12 qa and 12 xbO reuses
increase cells touched once per TIE from 8,253,508,901 to 8,761,035,173.
These counts exclude U3, ZZ, BZ, masks, weights and layout padding.
The leading packed sources are the 36 af parts and 12 as arrays. Together
they account for 6,598,365,840 cells (about 80%). Benchmark these after qa.

[Smallness](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-1-machinery.md#L1250)
explains why a linear interface is useful. Each read contracts a column with
a public vector into U3. Ternary combinations applied after committing to
the matrices and U3 tie those reads to bounded digits in ZZ. Once the
nonlinear checks reduce to claims and chi is sampled, the remaining
obligation is one masked linear equation per segment. In particular qa
has 65 reads in G and 9 in A but only two TIE terms with independent weights.
Keep both commitment references identical, including the layout identifier.

| Source | Linear functional and reduction |
|---|---|
| Packed M | With x = chi^128, use x^i times L_j = sum_u chi^u Theta[j,u], scaled by −chi^(NCm+first_mu). B contracts rows and runs column sumcheck. C eligibility depends on the padded height. |
| U3 | One extension row with accumulated READ and other coefficients. For B split into two base limbs and evaluate at the same column point, recombining with the extension basis. There is no common power vector across columns in general. |
| ZZ | 128 rows. Combine TIE and READ using chi^u and both digit halves with relative scale 1024. Keep lookup row weights separately. Use multiple evaluations or one quadratic sumcheck over the full coefficient table. |
| BZ | 32 by 2048. Two lookup products plus the all-ones row with column weight 2^(col mod 32). Batch the three products before opening. |
| Masks | Commit the segment mask row first. Include its coefficients, hidden values, index masks and constants in the aggregate. Revealing TIE subtotals, terminal values or unmasked rounds requires a separate disclosure analysis. |

[Weights](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-5-weights-in-the-table.md#L165)
have 386 units and 3,076,080 live rows rounded to 3,076,096 by 2^18 columns.
The 33 + 11 × 32 + 1 claims merge into 13 pending masked rows of the form
Gamma W eq(psi) + beta c_mask. Preserve request sealing and shared table
checks. For an isolated B control, contract columns at psi then reduce
arbitrary Gamma over up to 22 row bits. With columns contiguous, W-block
width 2^18 aligns one row per block for a possible C0. This is a shape
observation only. The shared multi-request chain and a feasible sharded
schedule need separate validation.

## Conditions for B

Use the [row normalization and sumcheck](flashprove-qa.md). For Akita
p = 2^64 − 59, p mod 8 = 5, hence v2(p²−1) = 3. For nonzero chi every
a = chi^(128 × 2^k) has odd order, so 1+a cannot vanish. Zero chi gives
a = 0 as well. This removes an exceptional case for packed TIE. For ZZ
with exponent stride one, a = −1 is possible. Use a general row sumcheck
there or handle the singular case explicitly.

Keep the original three base-2^20 lanes per packed word. A change of
extension degree does not change their radix. Check signed bounds and the
unused lanes of the last word. The original [field and encoding](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/FORMAT.md#L98)
also change characteristic. Recheck integer constraints, sampling, lookup
and mask distributions before porting. Preserve scales, rounding and
forward order and compare integer intermediate tensors and logits.

For qa, 21,846 rows become 32,768. To enforce a zero tail, sample a fresh
point after commitment and check that the multilinear extension of the
entrywise product of the tail indicator and M vanishes there. Reduce by
quadratic sumcheck to a PCS opening and a public selector evaluation.
A false tail survives the initial test with probability at most 24/|E|
per polynomial before sumcheck error. Alternatively split the live prefix
into dyadic slabs with the appropriate x^offset. Columns with zero public
weights are irrelevant only if every use excludes them.

Bind field, statement, owner commitments, dimensions, padding, segment,
coefficient seeds, masks and claimed aggregate before reduction. Absorb
each round before its challenge and all evaluation claims before PCS
batching. Add compatible terms inside one sumcheck. Different row points
require separate authenticated evaluations or another reduction. For
uniform independent challenges the added quadratic error is at most
2r/|E| for r rounds, including 18/|E| for one nine-round batch. For
chi batching Q = 128 (NX + sum_mu nextpow2(packed rows)).
The sum of Q alone is 578,705,664, about 2^−98.9 after division by p².
The actual degree bound also includes NCm per segment. This partial union
bound excludes the original subprotocols, new batching, PCS and Fiat–Shamir.
It gives no 128-bit security guarantee.

## Geometry and C

[Schedule results](results/qa-layout.csv) use three dense 24-variable
polynomials with 512 columns each. The planner copy forces just the root
split. The existing catalog validator and key resolution accepted all six
native schedules. Payload estimates exclude the external reduction.

| D | P | low rounds for C | blocks per poly | partial KiB | root output coefficients | folds | native PCS bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 128 | 3 | 64 | 192 | 18787968 | 5 | 74433 |
| 2048 | 64 | 2 | 128 | 384 | 23260800 | 5 | 75197 |
| 2048 | 32 | 1 | 256 | 768 | 39284352 | 6 | 75619 |
| 2048 | 16 | 0 | 512 | 3072 | 79209600 | 6 | 75852 |
| 1024 | 32 | 0 | 512 | 1536 | 41227904 | 6 | 75619 |
| 512 | 64 | 0 | 512 | 1536 | 41227904 | 6 | 75619 |

The padded input alone is 384 MiB at eight bytes per element. Partial
storage counts physical opening coefficients before digits. Setup ranges
from 8.25 to 132 MiB at the same width. These are component sizes.
For fixed input size, inner digits times inner rank gives a first-order
commitment work proxy of 4, 4, 4, 4, 11, 22 respectively. Ring dimension,
outer work, transforms and hardware affect timing.

For padded height R and block width DP, the number of low column bits
inside a block is max(0, log2(DP/R)) capped by the column bits. At DP =
2^18 the 32768, 16384, 8192 and 4096 row classes need 3, 4, 5 and 6
rounds respectively for 512-column tiles. Only qa was planned.
With qa at C3, the remaining vector per polynomial has 64 entries.
B's last six rounds process only 3 × (64−1) = 189 pairs after the first
three rounds. Removing them saves 192 bytes of compressed round scalars
before accounting for changes to the opening. Both paths still contract
the source. C0 can avoid that separate scan only if the PCS consumes the
weights directly during its own pass.

For a proposed root, write the scalar relation as sum over polynomial b
and block h of lambda[b,h] times the common inner and position contraction
of M[b,h]. In C3 lambda is the low-bit interpolation of L at the first
three challenges. In aligned C0 it is L times the slab power. Apply lambda
after the ring-to-field projection. Linearity preserves the scalar identity
and leaves digit norms unchanged if no short witness is multiplied by
lambda. Keep polynomial-specific weights through the fold. In general
sum_b lambda[b,h] v[b,h] cannot be recovered from a single precombined
sum_b rho[b] v[b,h] unless the two coefficient vectors are proportional.
Test this obstruction before implementing a compact verifier.

Audit Akita's subring_coefficient_packing.rs, packed_direct.rs and
relation/evaluation_trace.rs at the [pinned checkout](README.md).
Replace factored block-point and prefix computations with authenticated
public vector contractions, initially linear in the block count. Check both
extension components, recompute weights from bound seeds, and prove the
fold still enforces the projected relation for adversarial partial values.
Reusing the suffix requires identical incoming relation shape, norm bounds
and challenge assumptions. Native schedule validation establishes none of
these changes. Next compare B against a scalar C3 fold consistency test,
including cancelling mutations across polynomials. Keep 1024 × 32 as the
smallest-output C0 control with lower inner rank. Measure passes, proving,
verification and peak memory separately before choosing a replacement.

## Reproduction

Use the patched Akita tree from the [qa experiment](flashprove-qa.md) and
the release dependencies of that build. The inventory specializes the
published example at FlashProve 9e2bdd8ff5bf9c62f18263d7dac189b0400b260c.

```sh
python3 research/flashprove-layout.py /path/to/FlashProve
python3 research/qa-layout.py /path/to/akita /path/to/target/release/deps
```
