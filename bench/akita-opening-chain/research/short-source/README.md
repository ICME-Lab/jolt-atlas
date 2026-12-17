# I0579 — One committed digit at the vocabulary readout

Prepare [the original reader and data](../vocabulary-proof/README.md), [both split builds](../split-opening/README.md) with its generated h100.py, and the [width catalogs](../width-catalog/README.md). Work from here with absolute paths. Use the previous pinned toolchain and checkpoint. Keep the unmodified split-opening directory, including each scratch src, control PTX and binary, unchanged while forming the bundle.

~~~sh
set -eu
d="$WORK/short-source"
r="$PWD/../../results/short-source"
ref="$PWD/../../results/vocabulary-proof"
mkdir -p "$d" "$r"
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
CARGO_TARGET_DIR="$MAC_TARGET" bash build.sh "$d/mac" mac
"$PY" -Bu preflight.py "$d" "$r"
export ZIG
CARGO_TARGET_DIR="$LINUX_TARGET" bash build.sh "$d/build" build
"$PY" -Bu pack.py "$WORK/vocabulary-proof" "$ref" "$d" reuse
~~~

[Preflight](preflight.py) derives a six-byte entry per nonzero byte correction. Use a little-endian u32 flattened index and an i16 multiplier of 256. The ten-bit list is empty. Only registration and the author see private/W. Each new reader takes the list, pinned registration, specific catalog and the usual public inputs. The registration reconstructs the declared grid from the signed low plane and every listed or unlisted correction. The complete model identity and transcript bind the offsets with length-delimited hashing. The application uses the original matrix in scores, residuals, prefix decisions and all reductions. Convert claims and retained halves only where the PCS requires the actual committed plane. See [the arithmetic](../../../../research/intents/I0579-short-source.md), [claim conversion](short.rs), [dispatch](adapt.py) and [kernel](digit.cu).

Use one guarded Secure H100 and the existing Q10 file on the retained 300 GB Network Volume, following [the CUDA procedure](../cuda-readout/README.md). Check the bundle manifest, control executable and PTX against the previous build. Keep only logs and receipts for publication. Stop after collection and keep the independent 1200 s stopped-idle guard. The three runs on item 996 compare both native arrays in the process. The 72 timing runs use all six permutations of 8, 10 and 12 per request and method. Each pair uses two fresh processes. Every control packet must match the earlier full digest. For each new statement the 996 digest must match the Mac author, every repetition must match its first digest and all policy decisions must be unchanged.

~~~sh
"$PY" -Bu verify.py "$d" "$RETURNED/results" "$r"
~~~

[Validation](verify.py) checks returned receipts and replays all three transferred proofs at independent Mac readers. Warm time starts after setup, the original weights read, device initialization and local recommitment. It includes checking the registered identity, application proof, list correction, both callbacks and recursive opening. The setup, initial file reads, writing the packet, verifier and decoding policy have separate costs. Wall times include process launch and exit. The ratio in each result row is the median of the six within-rotation control times divided by the respective candidate times. The peak allocated field is explicit device bytes. RSS is host peak per process. The list describes public information reusable at registration and stays outside the per-request packet.
