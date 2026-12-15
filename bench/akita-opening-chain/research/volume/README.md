# Persistent Maverick source

[I0238](../../../../research/intents/I0238-volume.md) separates one-time acquisition, worker startup and online work. Keep one 300 GB standard network volume at the same data center as each worker. Use the existing project expense limit including storage. Keep the independent 1,200 s Pod deletion watchdog running from before provisioning, confirm deletion and keep the volume. A replacement worker must use the same volume and a separate /workspace mount. Check the attached ID, mount and non-root write access first. Only one worker writes.

## Initial population

Use the previous [route worker](../maverick-routes/README.md) for parts.py, source.json, policy.txt, weights.sha256 and KL.bin. Copy pieces.csv from ../../results/single-root and heights.bin from the unpacked [synthetic model worker](../model-opening/README.md) into that worker directory. Set WORKER to this directory and SEED to an existing empty scratch directory.

```sh
python3 -B pack.py "$WORKER" "$SEED"
(cd "$SEED" && tar xJf bundle.tar && shasum -a 256 -c inputs.sha256)
```

Transfer the archive to an isolated working directory on the Pod. Extract there and run `python3 -Bu h100.py` as the non-root owner of /workspace/akita-maverick-v1. Do not put executables on the shared volume. The worker retrieves only the missing public intervals. It writes each in its own temporary file, syncs and renames it. A complete index has 1,155 intervals. Copy results/ranges.txt back to the controller. This catalog pins the names, offsets and lengths for the reader. The five independent public SHA-256 digests authenticate the original files.

| Within akita-maverick-v1 | Contents |
|---|---|
| gguf/ | Source shard index, byte offset and SHA-256 in each filename. Concatenating each shard in ascending numeric offset order recovers its exact bytes. |
| layout/ | Tensor map, source hashes, packing and height maps, policy and constants, per-tensor exponents and integer checksums. |
| ranges.txt | Completed range catalog. |
| registration/ | After acceptance, two CRT residue arrays in residues.bin and eight CPU check blocks in direct.bin, with the return receipt reuse.json. |

## New worker

Place the external ranges.txt in the [product build directory](../maverick-products/README.md) before calling package.py. No request for source data is issued by the reader. Twelve threads read disjoint ranges into a single host copy while five hashers and the GPU process completed prefixes. The wall time from read submission to the last delivered byte includes startup of those threads, native caching and contention. It excludes index checks, any remaining hashing and the remaining conversion work. Report the end times separately. A new Pod removes the previous client cache as a dependency. The storage service might retain hot data.

Omit reuse.json on first registration. After a complete validation, save the independent results/reuse.json off the volume. Include that receipt under WORK on subsequent builds for the same catalog and layout. The reader checks the key, byte counts, both hashes and the recomputed registration pin. The saved data are derived from fixed inputs, never client traces or responses to fresh challenges.

For the small offline check use `python3 -B /absolute/path/to/volume/check.py` in a disposable copy of the extracted product archive with NumPy. It uses a temporary directory and a synthetic transport. It does not check device arithmetic or measure network throughput.
