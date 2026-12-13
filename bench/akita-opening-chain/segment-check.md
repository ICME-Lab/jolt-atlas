# Evidence for the clear segment interface

Run in this directory with the checkouts in [the field test](flashprove-ext2.md)
and [the Akita experiment](README.md).

    python3 research/psc-fields.py ../../../FlashProve ../../../akita-cuda --boundary
    python3 research/segment-budget.py
    cargo +1.99.1 run --release --locked --bin flashprove-qa -- --mixed

## Equation emitted by the verifier

The [host harness](research/segment-check.h) exercises the pinned
[HFork](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/verifier/src/vf_subproof_engine.h#L369),
[PSC](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/verifier/src/vf_sumcheck_psc.h#L120)
and [doorH](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/verifier/src/vf_subproof_segment.h#L326).
The runner extracts the real definitions of the affine accumulator,
rowWeights, doorH, ReqTerm and ReqEquation. It supplies fixed coins,
a test segment frame and a capture at close(eq). The transcript, array
mapping and end-value checks in this harness use synthetic data.

For each of six PSC forms use the scalar device-header prover with the
CPU round engine, compare its full tape to the reference, then pass the
tape through the verifier. Add the terminal evaluation claims on 8 by 4
tables with repeated names across owners. Exercise both product-form
row weights and one term per nonzero row. Expand each emitted term into
cubic witness limbs, apply the Direct projection and compare with the
independent cubic residual. Fixed projection coefficients test algebra
only. A live verifier must sample after binding the claims.

[Results](results/segment-check.log) cover 12 cases, each with a wrong
input target and a +1 alteration of each tape scalar (290 rejections
in total). Owner substitution, term deletion, target changes, missing
slot marks and an undischarged claim were also detected in each case.
A separate zero-mask product-tree chain verified the 536-byte proof and
rejected 1,072 bit changes, length changes and a wrong root.

For slot j the contribution is LS[j] times (shown[j] − mf[j] mask[j]).
Fixing masks to zero at both endpoints retains LS[j] shown[j] in the
constant and removes only the mask inner product. Keep slot checks,
claim counts, transcript order and terminal constraints. Dropping the
mask term from a normally masked proof failed in all six controls.
The tests leave the slot structure intact. They do not justify deleting
Y rounds, changing SEND padding, or allowing prover-selected masks.

## Sampling and timing

The original [qa experiment](flashprove-mixed-qa.md) used byte modulo 3
for synthetic inputs. For that distribution the two signs together have
mass 171/256. The argument in [rng.h](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/iop/rng.h#L344)
would only give about 74.51 bits for this event after 128 combinations.
The old experiment tested linear identities and did not run that range
argument. The revised fixture decodes two bits as 0,+1,0,−1 as in
[BitsDraw](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/blocks/chain/rounds.h#L630).
It still uses its own SHA3 transcript. The [rerun](results/qa-trits.log)
uses ordinary Akita openings on synthetic qa separately from doorH.
For the actual range argument fix packed tables, U3 and read vectors
before sampling Theta. Bind ZZ and BZ afterwards, before final batching.
Check the original zero-column rules and owner consistency.

## Conditional error budget

The [inventory](results/flashprove-arrays.csv) was regenerated from
the pinned full layout and matched byte for byte. The [calculation](research/segment-budget.py)
uses separately padded rows and columns, with cubic limbs in parallel
tables. Each of 25 readers has a largest table of 28 index bits.
Assume one common Direct sumcheck per batch of already fixed reader
claims, at most 28 variables after compatible padding, a fresh cubic
batching scalar per batch, and ideal independent challenges. For B batches
the partial interactive bound is

    25 / 2^128 + (578705664 + 25 − B) / p³ + 57 B / p².

The terms cover the original SMALL estimate conditional on its premises,
the Q part of chi batching plus combining readers, and Direct. The
[scenario table](results/segment-budget.log) gives 117.50 bits for
25 batches, 120.02 for four and 121.64 for one. Four leave about 1.17%
of the target error budget. These are upper bounds on selected errors,
not estimates of attack cost. An individual 128-bit per-query target
in Akita is not an end-to-end bound.

Test one to three batches next. The scheduler must preserve challenge
dependencies and opening authentication, including different shapes
and earlier owners. No such full-model schedule is demonstrated here.
Account separately for NCm, lookup and other model checks, shared weights,
additional reductions, PCS binding and Fiat–Shamir. The sample count
argument needs the real commitment order. An actual G walk, its CUDA
prover and Akita verification of that same emitted equation remain open.

## Native cubic port and one Direct opening

Use the FlashProve checkout on codex/akita-fp64. The historical
`--boundary` command still builds the pinned overlay. For the native
headers and the patched Akita checkout from the README, run

    export PSC_DOOR="$(mktemp -d)/eq2"
    python3 research/psc-fields.py ../../../FlashProve ../../../akita-cuda --native
    cargo +1.99.1 run --release --locked --bin flashprove-qa -- --door "$PSC_DOOR"

The C++ harness fixes one zero-mask equality-weighted quadratic example.
It evaluates each verifier term on the two 8-by-4 tables in owner order.
The statement file holds the cubic target and 64 cubic coefficients.
Only the prover reads the separate `.witness` file of 64 cubic values.
Both files are local test inputs. A deployed verifier must obtain the
statement from its own authenticated walk.

Write cell i as the sum of its three base coordinates times the basis
elements 1, X and X². For coefficient c[i], column i of table k has
weight c[i] times basis element k. Each table has 128 rows and 512
columns. Row powers at zero select row zero. Unused columns have zero
weight. This deliberately sparse layout reuses the existing test
schedule. It gives no information about packing efficiency for a model.

Direct absorbs the commitment, the cubic coefficients and the target
before sampling projection weights in Akita's quadratic field. The
sumcheck then ends in a single opening of three base tables at the
same point. Five negative tests alter a coefficient, the target, a
sumcheck round, a PCS byte and two compensating endpoint values.
Reported byte totals exclude the commitment, statement and PSC tape.
The original synthetic PSC coins are fixed before the Akita commitment.
The test does not establish the required order of a full G transcript,
a security level, hiding, or model accuracy.

See the [native run](results/akita-native.log) for the host controls and
the A40 tests. The first clear token run failed eight checks that
expected a late write to affect a coefficient multiplied by zero.
The rerun checks the unchanged equation and zero Y coefficients, then
changes the kept factor in the terminal equation and requires rejection.
The random-pad cases retain the original fault injection. GPU tests
and the CPU Direct opening use different fixtures.
