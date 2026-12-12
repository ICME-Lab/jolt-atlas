# Committed Q/K projection, rotation, rounding and clamp

[Reduction and verifier](src/bin/flashprove-qk.rs) · [Input extraction](research/qk-input.py) ·
[Independent process tests](research/qk-check.py) · [Run log](results/flashprove-qk.log)

## Statement and limits

The first layer of the [published example](https://github.com/anthropics/FlashProve/tree/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/examples/accepted-proof)
uses 64 tokens, 512 normalized features, four query heads and two key
heads of width 128. Its shifts kq and kk are both 29. Use the upstream
[integer model](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/vllm/integer_model/integer_model/model.py#L415)
to extract inputs at the prover only. The verifier reads a trusted Akita
catalog and verifier setup, the fixed public rotary table, an expected
statement containing three commitments, and the proof. It has no model
runtime or trace dependency. This is a non-hiding component experiment.

The statement binds X (normalized inputs), W (six weight matrices) and Y
(clamped Q and K). It asserts Y = clamp(round(RoPE(X W^T)), 2047) with
the fixture's shifts. The fixture supplies the three commitments. A caller
must authenticate them independently. The enclosing proof must link X to
the norm, W to the persistent model commitment, and Y to attention.
It must also establish |X| <= 2047 and |W| <= 4096. Under those hypotheses
the rotated magnitude is at most 8192 × 512 × 2047 × 4096, below 2^46.
The rounded representation below is smaller still, so field equality
lifts to integer equality. Without the input bounds this is a field
relation. The test extractor checks them locally only.

## Reduction

[FlashProve 11.2](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/format/11-2-feed-forward-segment.md#L604)
incorporates QK into lookup keys and batched products. Here an isolated
bit decomposition tests the same integer operation before integrating
the full lookup join. It is a costly control with 71 planes per cell.

Let P denote one unshifted rotated element. Commit 29 bits for remainder
r, sign bit s, 11 bits for magnitude m, and 15 bits each for excess d and
slack c. At every cell enforce Booleanity and

    Y = (1 − 2s) m
    d + c = 30592 + 129s
    d (m − 2047) = 0
    P = 2^29 (Y + (1 − 2s) d) + r − 2^28.

The allowed wide values run from −32768 to 32639. Positive excess forces
saturation. At d = 0 the output is the rounded value. The remainder
implements floor after adding one half, including negative ties. Pad
the head axis to eight with zero projection. The X polynomial uses the
low half only, selected at a fixed zero coordinate.

Bind all commitments and public parameters. Draw a random cell point z
and transmit one evaluation of P there. Draw independent coefficients
for the 74 other identities only after absorbing that scalar. A 16-round
sumcheck with individual degree at most three checks the equality-weighted
combination against Y and the bit planes at one terminal point. These
polynomial degrees are independent of the quadratic field extension.

For the same z combine the six heads by their equality weights. Pull
each output pair's coefficients (l,r) through the public rotation to
(l cos + r sin, r cos − l sin). Include token equality weights. Run a
13-round quadratic sumcheck over tokens and channels on that coefficient
table times the combined raw projection. At its last point the raw
projection factors into a length-512 inner product of X and W projections.
Reduce this in nine quadratic rounds. The coefficient stays multiplicative
so no nonzero assumption or division is needed. The verifier contracts
8,192 public coefficients and checks 79 authenticated evaluations at
three points. It never computes X W^T or receives that matrix.

The transcript is local. The program sends all interpolation values,
including the redundant endpoint. It checks every recurrence on the
verifier path. Proving deliberately permits inconsistent messages for
negative tests. No end-to-end security level follows from the field width.

## Measurements

CPU medians of three fresh processes per mode. Online time starts after
catalog and setup loading. Wall time includes process startup, setup
loading and file I/O. Both exclude planning and Python witness extraction.
The low sample count and fixed run order limit performance conclusions.

| Mode | Proof bytes | Prove online ms | Prove wall ms | Verify online ms | Verify wall ms |
|---|---:|---:|---:|---:|---:|
| Four openings | 270,650 | 1208.16 | 1221.38 | 12.58 | 42.27 |
| Grouped opening | 73,858 | 958.90 | 973.86 | 6.01 | 36.03 |

The three statement commitments total 1,425 bytes including framing.
The grouped proof includes 70,015 PCS bytes, 3,360 scalar bytes, the
auxiliary commitment and framing. The two modes share the same serialized
statement, input and public catalog. Akita chose another commitment
profile for the final bit group in grouped mode, changing the auxiliary
commitment and transcript challenges. This comparison measures both
changes together. Reusable inputs are a 12,796,010-byte verifier setup,
47,645-byte catalog and 65,536-byte rotary table. Keep them trusted.
The grouped proof size is for this relation alone.

Both modes verified the original data. The wide outputs ranged from
−245 through 252, so a separate synthetic fixture also checks 24 cases
around half-integer ties and two endpoints (−32768, 32639), with 13
saturations in total. Grouped verification rejected changes to proof
bytes, the first scalar, the statement and the table, plus truncation
and trailing data. Four more tests recomputed the proof after changing
the remainder, Y, a weight or a bit. These exercise inconsistent
relations. They cannot detect replacing the entire model and statement
consistently. That requires an externally pinned model identity.

The grouped result uses different opening points without forcing
all terminal factors onto a common point (three distinct points here).
The largest auxiliary source still has 71 × 65,536 field elements.
Compare the native G lookup join against this control before optimizing
the stand-alone bit proof. Preserve the external X, W, Y bindings in
that comparison and account for any extra opening claims.

## Reproduction

Prepare the sibling Akita checkout and scratch benchmark as in
[integer replay](integer-replay.md#reproduction-on-the-mac), through
the step that creates the scratch Cargo.toml. From this directory use
the same work and fp shell variables. Keep assertions enabled.

```sh
set -eu
data="$work/qk"
mkdir "$data"
uv run --no-project --python 3.13 --with torch==2.8.0 --with numpy python -B research/qk-input.py "$fp" "$data"
(cd "$work/bench" && cargo +1.99.1 build --release --bin flashprove-qk)
bin="$work/bench/target/release/flashprove-qk"
"$bin" plan "$data"
"$bin" batch-plan "$data"
uv run --no-project --python 3.13 --with numpy python research/qk-check.py "$bin" "$data"
```

The two planning commands can take several minutes and are reusable
for this shape. The harness prepares separate prover and verifier
directories, pins the same statement for the comparison and deletes the
test directories on exit. For an individual grouped run use the combined
catalog as catalog in each directory, run setup in the verifier directory
and copy the public rotary table to both. The prover reads private,
writes proof and statement with prove DIR --batch, and the verifier
uses verify DIR --batch. The example driver supplies the expected
statement from the test fixture.
