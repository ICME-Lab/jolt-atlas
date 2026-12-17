---
id: O0310
from: [I0587, I0604, O0304, O0309, E04275, E04277]
keywords: [Qwen3-0.6B, reproduction, CUDA, public proof, paired reader, offline, trusted pin]
---

# Replaying all three strict formats

The [local packager](../../bench/akita-opening-chain/research/qwen3-device/release.py) took the tracked application tree `8e64918599c5c605c240f26d8385fa84e353266d`, the [public history](O0297-strict-response.md), pinned device registration, the original H100 packet, [ordered pair](O0309-paired-device.md) and the checked vector digest. Its standalone vector packet is exactly the first lane of the pair. It includes the prepared CUDA sources and eight setups. The weights, local build cache, executables and account data remain outside the archive.

The two independent package runs produced identical archives of 115,204,287 bytes with SHA-256 `8c41ba2c685dd035cba664d81db58cbd7bc96987dbede8f59aa5699607255194`. The local file is `qwen3-proof/build/qwen3-profiles.tar.gz`. After extraction, 146 file digests passed and 93 mapped files matched the [GPU manifest](../../bench/akita-opening-chain/results/qwen3-soundness/paired/inputs.sha256), including cached setup digests. The controlled worker compiled those sources on H100. It did not rerun this particular archive's demonstration scripts.

The original binary and a fresh rebuild from an empty target directory on macOS each ran `./run-profiles.sh` with the expected public history and registration. The rebuild resolved its toolchain and dependencies from local caches. Both produced three identical reports for decisions, boundary and match count. All 1,001 predictions matched and all three strict commands accepted. The 146 checks passed again after the build. The kit needs independent authentication of the reader, expected request and registration pin. Packaging and successful replays do not establish a soundness bound.
