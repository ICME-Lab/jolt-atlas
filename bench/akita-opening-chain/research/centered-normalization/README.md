# I0517 — complete hidden normalization

Use the local Q10 [trace layout](../reverse-scale/README.md) at TRACE, the integer library from [bounded-scale](../bounded-scale/README.md), and Python 3.12 with NumPy. WORK is the common scratch parent. The geometry uses the ten historic inputs from short-rectangle. Reference uses four of those inputs and the rank_switch counters from bounded-scale.

```sh
set -e
d="$WORK/centered-normalization"
mkdir -p "$d" ../../results/centered-normalization
python3 -Bu geometry.py "$TRACE"
python3 -Bu reference.py "$TRACE" "$WORK/bounded-scale/norm.dylib" "$d/data" p54 p216 p1001 wiki23
```

[Geometry](geometry.py) accumulates the exact row energy using the old rule. V is the sum of all X² and Y² in a physical lane. The last logarithm uses an honest independent sign experiment and a union bound over the 128 answers in each lane. Support bytes count transcript challenges. The response includes four bytes per signed answer and one packed parity bit per lane. [Reference](reference.py) derives the old rule from integer roots and the adaptive rule via the separate C++ kernel. It packs signed low arrays, the old auxiliary, and every occupied high time vector with the public bitmap. Inputs, outputs, gains, directory and the whole packed reference are hashed independently. The chronological hashes use little-endian i32. The packed reference uses little-endian i16.

## Isolated author and reader

Use the same external Akita checkout as [qwen-fold](../qwen-fold/README.md) and Rust 1.99.1. Use the exact revision recorded with that experiment. Cargo runs sequentially. The timing script uses macOS time -l. The build extracts the signed source interface and [two-pole tree](../common-proof/ranges.rs) into a scratch package. There is no change to the workspace proof surface.

```sh
set -e
export CARGO_TARGET_DIR="$d/build/target"
nice -n 16 bash build.sh "$AKITA" "$d/build"
nice -n 16 python3 -Bu trials.py "$CARGO_TARGET_DIR/release/centered-norm" "$d" register check trials
```

The [comparison](trials.py) starts with the prior reference.csv, words, original gains and bitmap. The planner derives a trusted one-group schedule per shape. A separate registration process commits to the independently generated i16 columns with the same deterministic Akita commitment algorithm. Its expected digest covers protocol version, schedule, length, rule, gains, bitmap and commitment. This is the experiment's statement boundary. A valid digest alone cannot link a state to a model. For externally committed private sources the party providing the statement must establish the binding independently. The same digest is used for the two original arms and separately for the two switch arms.

An author loads chronological X and derives its own outputs and signed columns. A reader process uses the expected digest and catalog pin, a directory containing only gains and bitmaps, and the proof. A packet contains five length-prefixed frames for the native commitment, side data, bounded signed answers, reduction and opening. Count the directory and statement digest separately. The catalog, dimensions, arithmetic identifier and registered gains are external. Public energies, histograms, displacements and the bitmap can disclose private information. The reader is independent of the source files but runs on the same host and uses the shared reduction code.

- [data.rs](data.rs) covers the physical time XOR, signed decomposition, adaptive coefficients and side data. Legacy and centered use a 24-bit denominator. Single and fallback use the rank switch. Legacy and fallback enforce the explicit low and high intervals. The latter adds a dummy zero key alongside the adaptive label. The author requires an eligible split so the exact fallback is available.
- Bind the complete statement, branch, side data and commitment before drawing the [binary support matrix](sign.rs). Bind signed answers before either product pole. Test counts on every padded slot. Histogram comparisons use the common product routine. Each fresh pole must miss the alphabet. The [sign transpose](sign.rs) joins after the first log₂(m) time rounds.
- [coeff.rs](coeff.rs) splits each terminal into public and private terms. [sum.rs](sum.rs) reduces time and channel, checks the terminal coefficient contraction and authenticates the sparse high terms through a fresh rebasing and a common opening. The degree-three rounds send the constant, quadratic and cubic terms. The next two reductions need the constant and quadratic terms. [main.rs](main.rs) binds the reduction bytes and all side data in the final native opening.
- Honest overflow is exit 74. The timing harness retains the attempted author cost, records the failure, and runs the direct branch for the identical statement. No second binary matrix is sampled. A forced test uses the same status after evaluating an honest response. Other failures stop the trial.
- [Tests](tests.rs) include the three-bit displacement limit, signed carries, integer roots, cubic evaluation, shifted padding, response transpose and magnitude. Packet mutations can fail before the check they modify. Fresh false energy, high, gain and response experiments use new transcript draws and check that a false reduction reaches a failing terminal. These are implementation controls, independent of a formal security proof.

[Registered pins](../../results/centered-normalization/registered.csv), [controls](../../results/centered-normalization/checks.csv), [trials](../../results/centered-normalization/trials.csv) and [summary](../../results/centered-normalization/summary.csv) retain all rotations. Trials use four Rayon threads and one BLAS thread. Warm author seconds start at witness construction and end after the native proof. Warm reader seconds start before checking the statement and end after verifying the opening. Startup, backend construction, setup, reading and file I/O are outside those intervals. Wall and maximum resident bytes include the whole isolated process. The response support is derived by the transcript and contributes no wire bytes. Summary ratios divide each run by the corresponding direct original run before taking the median.

The mathematical [argument and scope](../../../../research/intents/I0517-centered-normalization.md) require the field checks and source binding for the entire relation. No guard for a residual update, proof of model weights, generation check, privacy or bound on total Fiat–Shamir security follows from this experiment.

The [four-row variant](../lane-gram/README.md) adds [gram.rs](gram.rs) for the first time reductions. The original reader accepts the resulting packets unchanged.
