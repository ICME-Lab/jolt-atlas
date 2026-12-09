# CUDA proof implementations

- [Akita commitment and opening](akita/README.md)
- [BitZ opening](bitz/README.md)

## Updating upstream code

Each dependency has a manifest in [upstreams/](upstreams/) with its Git URL,
pinned commit and source directory. A neighboring `.patch` holds the local
changes relative to that commit. Flock has independent CUDA and Rust pins.
The committed sources are ready to build, and the manifests and patches
remain usable when a PR is squash-merged.

Use Python 3.11 or later and run these commands from the repository root:

```sh
python3 cuda/update-upstream.py flock-cuda --check
python3 cuda/update-upstream.py flock-cuda NEW_COMMIT_ID
```

Replace `flock-cuda` with `world-bitz`, `akita` or `flock-rust` as needed.
The check recreates the committed sources from the pin and patch. An update
stages the new sources, patch and pin together. Review the staged changes
and run the affected checks before committing.

The updater delegates patch application and three-way conflict detection to
Git. On a conflict it prints the temporary checkout and commands to export
the staged resolution and retry. Resolve and stage the conflicts there as
you would in any Git checkout, then use the printed commands. Remove the
temporary checkout after a successful retry.

When updating Flock Rust, check the World BitZ lockfile against the vendored
package dependencies. If it needs to change, update it together with the
World BitZ patch so the recorded patch still reproduces the sources.
