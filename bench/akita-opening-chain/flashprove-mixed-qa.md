# Cubic qa claims against quadratic Akita openings

Run from this directory. Follow the [Akita setup](README.md) at b2a2506e
with the existing patch. Use absolute crate paths if Cargo attempts to
inherit this harness's workspace for Akita. This experiment needs no
new changes to Akita. Run the following commands.

    python3 research/mixed-linear.py
    cargo +1.99.1 run --locked --release --bin flashprove-qa -- --mixed

[Implementation](src/bin/flashprove-qa/mixed.rs) and [raw results](results/qa-mixed.log).
This isolates the packed matrix term in the [FlashProve smallness verifier](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/verifier/src/vf_smallness_test_members.inc#L389).
The columns use synthetic ternary streams and cubic chi. The row step
is x = chi^128. The clear target sums x^i L_j M_ij across three chunks,
omitting the common sign and segment offset. Each target is computed
independently by Horner evaluation. The fixtures share one 471-byte
commitment to three 128 by 512 tables. The two synthetic readers use
different rows and columns. No model transcript or mask is consumed.

The recorded timings below use the original v1 fixture. The [v2 check](segment-check.md) changes the synthetic ternary distribution and [reruns the same comparison](results/qa-trits.log).

## How the PCS connects

Use the fields, Rows and Conj identities in the [research plan](flashprove-mixed-plan.md).
The PCS accepts ordinary base table evaluations at L points. For a table
f with the low bit selecting adjacent entries, let g = f(0,·) + b f(1,·).
Then g(z) = (1+b) f(b/(1+b), z). The head coordinate equals 2−b.
Conj uses the same head with a conjugated tail for its second opening.
Each point authenticates all three tables. This is an external reduction
followed by the standard Akita API. Internal EOR, when scheduled, is
unchanged. Conj uses two separate proofs in this experiment.

Direct projects the fixed cubic target and each coefficient onto L with
the same F-linear map (1,λ,μ). Since M is over F, the resulting claim is
the sum of the projected coefficient times M over the full Boolean cube.
A degree-two sumcheck retains the low bit for one extra round. Its terminal
value needs one standard opening and no partials or packing conversion.

For each method the verifier evaluates the geometric row factor in
K tensor_F L by multiplying (1−z_i)+z_i x^(2^i) on the appropriate bits.
It contracts the 512 public column entries per chunk at the remaining
point before projecting the tensor coefficients. It never scans M.
After column preparation, cost per reader is O(log R + 3Kcols) for R rows.
Generating synthetic columns costs O(128 × 3Kcols) and is timed separately.
This does not establish logarithmic work in the column dimension.

## Two readers

For the joint case (seg=2), hash both query states and public targets in
order before deriving a fresh K scalar α. Combine targets and coefficient
tables as first + α second. Each verifier factor is the sum of two
independent tensor contractions at a common point. The shared witness
is opened once per point. Mixing in K before the projection avoids
scaling an already projected coefficient by a K element.

With fixed commitments, independent uniform draws and authenticated
terminal values, a false pair survives the first combination with
probability at most 1/|K|. A nonzero coordinate discrepancy survives
the L projection or partial batching with probability at most 1/|L|.
Each quadratic round adds at most 2/|L|. The bounds for the joint
fixture are 1/|K| + 31/|L| for Rows and Conj and 1/|K| + 33/|L| for
Direct. Direct at 24 bits of table index would cost 1/|K| + 49/|L|
for a pair. These local bounds exclude model errors, PCS soundness,
Fiat–Shamir and repeated reductions. They do not certify 120 bits overall.
The test uses its own SHA3 transcript. The synthetic ternary distribution
uses byte residues modulo three and is only fixture generation.

## Independent checks

[Python](research/mixed-linear.py) checks the [identities](results/mixed-linear.log)
on 252 basis witnesses for arbitrary dense cubic coefficients and 48
cases with cubic witness multiplication expanded into three base limbs.
For a live prefix, keep the full sum and the sum up to the low bits of
the cutoff. At bit i with low and high factors l and h, update the prefix
to l times prefix for a zero bit, or l times full plus h times prefix for
a one bit. Update full to (l+h) times full. This handles singular row
ratios without division. The 42 dense comparisons include 21,846 live
rows and 10,923 packed pairs, zero and minus one steps. These check
coefficients only. Excluding a tail from a sum cannot prove it is zero.

## Measurements and decision

One Apple M3 Pro run per case, release profile, no GPU. Prover time sums
reduction and opening. Verification includes synthetic query generation,
replay and PCS verification. Setup, commitment, public target computation
and negative tests are excluded. Bytes sum the actual PCS proof lengths
plus the calculated fixed-width reduction payload (16 bytes per scalar).
They exclude public inputs, commitment and outer framing.

| Mode | Two separate bytes | Joint bytes | Separate prover ms | Joint prover ms | Joint verifier ms |
|---|---:|---:|---:|---:|---:|
| Rows | 133673 | 66845 | 248.202 | 129.314 | 13.037 |
| Conj | 266060 | 132999 | 478.281 | 252.383 | 15.984 |
| Direct | 133517 | 66819 | 249.530 | 129.783 | 12.987 |

All nine cases passed. The 51 rejected variants cover reader or second
target changes, wrong aggregate, changed round, damaged PCS bytes and
two changed terminal evaluations preserving the scalar check. Rows also
changes a partial outside the checked diagonal. Conj substitutes the
first point for the second. Query generation dominates verification.
The small differences between Rows and Direct are insufficient to rank
their speed. Prefer Direct for the next control because it uses one
opening and discloses no extra partials. This does not provide hiding.
Rows may save substantial prover memory at full scale. Compare peak
memory with streamed coefficient generation before choosing a GPU path.

Next test the complete masked TIE and READ aggregate with irregular U3
coefficients and committed mask limbs. Authenticate the same padded
layout for all uses. Avoid exposing the isolated matrix targets in a
real proof. Only joint openings on the same committed tables were tested.
