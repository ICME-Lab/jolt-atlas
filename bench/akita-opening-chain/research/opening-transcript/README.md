# Where the transcript waits

Use the pinned [vocabulary proof](../vocabulary-proof/README.md) and the [split source](../split-opening/README.md) inputs. Preserve the unaccelerated reader as WORK/vocabulary-proof/original. Use separate writable scratch copies. SPONGE is the installed spongefish 0.8.0 crate. B300 is the existing opening-profile-b300-3a68ad68 archive directory from the earlier CUDA work. No new device is needed for the following steps.

~~~sh
set -eu
b="$WORK/opening-transcript"
out="$PWD/../../results/opening-transcript"
mkdir -p "$b" "$out"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
unset CARGO_TARGET_DIR
bash build.sh "$AKITA" "$SPONGE" "$b"
"$PY" -Bu measure.py "$b" "$WORK/vocabulary-proof" "$out"
"$PY" -Bu historical.py "$B300" "$out"
~~~

[Instrumentation](install.py) counts the actual 136-byte duplex on the caller thread. [Counters](scope.rs) split application, opening outside work and opening within work. The application interval begins before the first public challenge and ends before the binding digest. Native time is the batched prover call. These timings exclude dumping its log. Timers are in seconds unless labeled ns or ms. Details at zero keep the work timer, phase timers and counters. Details at one also time individual sponge calls. Message records include only lengths of 32 bytes or at least 4096 bytes outside work. The local sparse callback reads the matrix from disk and calls a C++ check. Treat its time as a diagnostic.

[Decoder](measure.py) counts the winning nonce again when it is checked. On previews the recorded counter identifies the fold trial. Recover the total nonce candidates from the eight-byte work absorbs after subtracting successful checks. A rejected preview also fingerprints its state. The all-work interval already includes its own sponge calls. Stage timers can include work. The residual subtracts both source callbacks. Never add overlapping intervals. An existing per-case local log skips that run, so start with fresh scratch to collect new samples.

[Historical](historical.py) pairs identical B300 proof bytes within one build family. The archived timing marks include decoding and witness arithmetic. Those readings have a different protocol and hardware from [the matched H100 trials](../slab-device/README.md).
