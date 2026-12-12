# Whiteout on two readers of qa

[Adapter](research/whiteout-ga.rs) · [Reproduction](research/whiteout-ga.sh) ·
[Results](results/whiteout-ga.log)

## Design decision

Keep the [fp64 Ext2 control](flashprove-smallness.md) intact. For the hiding
experiment use the native prime field in Jolt's
[Whiteout preview](https://github.com/a16z/jolt/tree/35c31989664a6c799c0ee1b88ad4878f8647d7a3/crates/jolt-akita/src/whiteout).
The [adapter](https://github.com/a16z/jolt/blob/35c31989664a6c799c0ee1b88ad4878f8647d7a3/crates/jolt-akita/src/adapters.rs#L50)
selects fp128. The [pinned Akita schedule admission](https://github.com/LayerZero-Labs/akita/blob/5648a3e1cb1f3e444e13e041f06a81a89ad8cdc2/crates/akita-params/src/zk.rs#L216)
rejects claim extension degrees other than one. Equal storage width does
not give a field embedding between these two characteristics. Only bounded
integer cells, digit values and ternary coefficients cross the boundary.
Compute the field arithmetic again in fp128.

The previous masked lookup still sent the final reduction coefficients
and evaluations in the clear. The new experiment uses
[hiding source commitments](https://github.com/a16z/jolt/blob/35c31989664a6c799c0ee1b88ad4878f8647d7a3/crates/jolt-akita/src/whiteout/row.rs#L37),
[committed pads](https://github.com/a16z/jolt/blob/35c31989664a6c799c0ee1b88ad4878f8647d7a3/specs/whiteout-masking.md)
and the masked Akita prefix. Commit the pads before the reduction
challenges. Absorb each masked coefficient pair before drawing that
round's challenge. Write each private scalar as its transmitted value
minus the pad at that slot. If c0 and c2 are the constant and leading
coefficients and s is the current claim, the next claim is

    r s + (1 − 2r) c0 + r (r − 1) c2.

Every factor multiplying a private scalar here is public. Thus the whole
chain minus the final weighted sum of evaluations becomes one affine row
over the pads. Insert that row into the same residual relation as the
Akita prefix. The [constant-term lift](https://github.com/a16z/jolt/blob/35c31989664a6c799c0ee1b88ad4878f8647d7a3/crates/jolt-zk/src/whiteout/lift.rs)
and Sigma response proof then cover the application check too. A negative
test adds one to that row after transcript replay, with all proof bytes
unchanged. This isolates the binding of the added equation.

## Statement

For each reader s, the 64 × 128 signed matrix Q is shared. C_s is its
128 × 128 ternary matrix and Z_s is represented by the two digit columns
of ZZ with the offset 2^17 removed. Check a random linear combination of

    Z_s[i,u] − sum_j Q[i,j] C_s[j,u] = 0.

The weights are a^i b^u and a second reader receives an additional factor
rho. These are local test challenges. The verifier only receives the
commitments, public coefficient material and masked proof. It does not
have the private polynomial handles, cells or unmasked evaluations.

Use the published 16-variable, 56-polynomial one-hot test shape. Each
digit plane selects one of 16 positions. Five nibbles encode a combined
offset Z value. Four column blocks per plane give 40 active Z polynomials.
The fixed-trit control adds eight for Q+50. The early variant commits Q+50
as a bounded dense polynomial and derives two independent, domain-labelled
trit streams from the commitment. Unused trace slots have zero weight.
These weights enforce a linear encoding relation only. Range and bitness
checks from the earlier fp64 proof are not linked across fields.

## Three TIE routes

- Base runs all 16 Boolean rounds.
- Index keeps four blocks as separate polynomial addresses. The fixed
  high bit selects the live half. Each power pair (1, u) gives the
  Lagrange coordinate u/(1+u) and scale 1+u. This accounts for six row
  bits. Only nine rounds remain. A singular denominator aborts the test.
- Reduce spends two additional rounds folding the four block addresses
  before the nine remaining rounds. The verifier expands the two
  challenges back into four interpolation weights. The PCS still binds
  all the original evaluations. The extra rounds do not shrink that list.

All three routes share the same source commitment within a comparison.
They draw fresh pads and distinct transcript challenges. These are
application-level counterparts of the [C experiments](flashprove-bc.md).
No change to Akita's internal fold, norm parameters or SIS checks is used.
A polynomial address is not a physical Akita block. A drop in round count
alone provides no proof of a runtime improvement.

## Adding READ to Base

After committing Q, derive ten equality vectors over the rows. G uses
the first and 64 unit vectors. A uses the other nine. Commit all 74 × 128
field entries U3[q,j] = sum_i phi_q[i] Q[i,j] before deriving either
ternary matrix. Commit the offset digits next. Add the following check
to TIE with coefficient beta^(q+1) for read q of reader s.

    sum_i phi_q[i] sum_u b^u Z_s[i,u]
      − sum_j U3[q,j] sum_u C_s[j,u] b^u = 0.

The verifier reconstructs public weights from commitments and challenges.
The new terms enter the same affine row because each term has only one
private factor. A general sum of row vectors need not factor over the
six row bits. For instance the sum of unit vectors at rows 0 and 3 has
a rank-two 2 × 2 slice. A single multilinear evaluation has rank at most
one on every such slice. Thus the Index shortcut needs another reduction
or more opening points for READ. Keep Base for this combined statement.

## Local CPU run

| Sources | Checks | Route | Rounds | Masked evaluations | Payload bytes |
|---|---|---|---:|---:|---:|
| Fixed trits | TIE | Base | 16 | 56 | 86,198 |
| Fixed trits | TIE | Index | 9 | 56 | 85,988 |
| Fixed trits | TIE | Reduce | 11 | 56 | 86,027 |
| Early Q | TIE | Base | 16 | 57 | 86,345 |
| Early Q | TIE | Index | 9 | 57 | 86,124 |
| Early Q | TIE | Reduce | 11 | 57 | 86,178 |
| Early Q and U3 | TIE + READ | Base | 16 | 58 | 86,356 |

Payload counts the native proof plus 16 bytes per masked coefficient,
masked evaluation and auxiliary scalar. It excludes source commitments,
public inputs, setup and framing. Native proof lengths vary with randomness.
Index saves exactly 14 transmitted round scalars (224 bytes) against Base
on TIE. No timing conclusion follows from the variable total lengths.

Seven proofs verified. Each rejected a wrong affine constant, truncated
rounds, a changed round coefficient, evaluation, response byte and trit.
The combined proof also rejected a modified masked U3 claim, giving 43
negative checks. The upstream opening test passed separately. These tests
cover transcript consistency and selected equations. They do not prove
soundness against a prover recomputing an invalid witness or certify
zero knowledge. The local transcript differs from FlashProve's. Product
lookups introduce private products and require further constraints before
claiming a hidden segment. The experiment uses synthetic inputs only.

## Reproduction

Run from this directory with Rust 1.99.1 and a Jolt clone containing the
linked preview revision. Use a private directory for the witness files.

```sh
scratch=$(mktemp -d)
cargo +1.99.1 run --release --bin flashprove-ga -- --matrices --group "$scratch"
research/whiteout-ga.sh /path/to/jolt "$scratch"
```
