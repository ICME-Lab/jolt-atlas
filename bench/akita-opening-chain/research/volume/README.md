# Active Qwen network volume

The active mount is the 50 GB Qwen volume in US-CA-2. Keep it across Pod deletions. Use the private current volume receipt and compare its exact ID, region and size with the API before starting a worker. Run at most one writer. Confirm the mount and unprivileged write access. Arm the stop and idle monitor before provisioning. The [migration manifest](../../results/volume/migration.json) covers all twelve files under `/workspace/akita-qwen3-v1` at the changeover, including five matching setups and the CUDA library. Check local trusted digests when loading data. Store only the artifacts for this model and the current experiments.

[O0289](../../../../research/observations/O0289-volume-move.md) records the move and read tests. [survey.py](survey.py) inventoried the old worker. [migration.py](migration.py) restored the objects and checked their bytes on the new one. Run [storage.py](storage.py) with the private ledger directory and public result directory, then [budget.py](budget.py) with the result directory. Charge both allocations during overlap. The former volume's retirement bounds its last reserved hour. Include new storage even during worker downtime.

## Historical Maverick setup

[I0238](../../../../research/intents/I0238-volume.md) separates one-time acquisition, worker startup and online work. The following procedures used the former 300 GB allocation. Do not run the Maverick population or registration on the current 50 GB mount. Reacquiring the public shards will require separately sized storage.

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

## Diagnosing a slow reader

Use pilot.py and fresh.py only as additional experiments in an extracted worker with the same reference files and mount. The pilot rereads the first twelve requested intervals, so later passes can hit the client's cache. The second control reads disjoint, previously untouched ranges, records wall time to the last byte and checks the hashes. Its records include the end of the final independent digest as checked_s. In this test the full reader was active concurrently. Initial allocation of the bytearray is outside the measured interval. The operating system may fault pages of empty arrays and new mappings during the read. The control cannot attribute a speed difference to a single OS or storage mechanism.

The initial full reader used fresh NumPy arrays. It was stopped early. The revised reader fills anonymous shared mappings with at most 4 MiB per call. See [O0088](../../../../research/observations/O0088-volume.md) for the full read and initial fill. Treat raw delivered bytes per wall second as an application measurement. It does not isolate network traffic from filesystem caching and conversion.

## Storage accounting

The former 300 GB volume was provisioned at `2026-12-15T10:15:09Z`. The local [receipt](../../results/maverick-products/h100/reuse.json) and [range catalog](../../results/volume/ranges.txt) are historical references for that model.

[Attempt accounting](../../results/volume/attempts.json) carries the cumulative compute guard into each run. For each project Pod count the larger of the posted cost and the sum of run durations through confirmed stop or deletion with 30 s extra per start at USD 5/hour. For every touched UTC hour include the larger of the posted charge and the reserve for each volume. Reserve USD 0.065 for the [former volume](../../results/volume/storage.json) and USD 0.012 for the [current volume](../../results/volume/storage-50.json) even with no active worker. Use the latest matching billing rows and run `python3 -B budget.py ../../results/volume` to include unposted hours. Early attempts preserve their original estimates. The authorization is USD 50 for the whole study. Recheck the guard and the storage horizon before another job. Only the study Pod is eligible for idle deletion. Release the active volume once research no longer needs it or before retention would exhaust the allowance.

## Automatic idle detection

Use [guard.py](guard.py) with runpodctl on the management host. Keep all Pod state and identifiers in a private directory outside Git. The controller supplies a fresh randomly named directory for each physical Pod with the preexisting IDs in before, the original id once known, and a new work directory for each run. Under the monitor's lock, arm(p,run,volume,work) records the run and starts a detached process before create or start. An existing worker must still be stopped on this volume and within its original idle interval. Mark started in the work directory after a successful launch. After fetching the artifacts call collected(p,run,work). The stop request follows automatically. A lost controller is bounded by the separate 1,200 s work deadline.

The monitor requires a confirmed stopped Pod with zero local volume disk. The [stop](https://docs.runpod.io/pods/manage-pods) releases the GPU and clears the container. A subsequent [start can be refused](https://docs.runpod.io/pods/troubleshooting/zero-gpus) if the original GPU was rented out. Recheck the model mount, hardware, price and SSH endpoint after each start. A fresh run cancels the old idle timer under the same lock. On expiry the monitor checks the ID, original name, preexisting list, volume, disk and stopped state before deleting. It rechecks absence. An external restart observed during the wait retires the old monitor. The monitor cannot delete the network volume.

Run `python3 -B guard_check.py` for simulated transitions without a cloud call. A stopped Pod cannot execute its own later cleanup. The detached process works while the chat and controller are inactive. Loss of the management host, network access or CLI authorization can delay its actions. Reconcile live state and receipts before the next use after an interruption.

[The observed lifecycle](../../results/volume/lifecycle.log) includes a restart of the stopped worker, a new stop after results were fetched, deletion requested at 1,201 whole seconds since confirmed stop and a separate check of the retained volume. The active limit and idle interval are independent. The former is a safeguard if progress cannot be reported. The latter starts at confirmed stop. A short gap in GPU usage while the job is active has no effect.

Once a new job produces driver.log, the watcher also polls for an independently stopped worker at intervals of about 30 s. This covers a stop before the controller reports completion. A quiet or missing log never authorizes early stop. An observed stopped worker begins its idle period even if collection is never reported. A refused restart without a fresh started marker preserves the original clock. Keep the monitor running on that worker while selecting a different host.
