# CUDA proof implementations

- [Akita commitment and opening](akita/README.md)
- [BitZ opening](bitz/README.md)

## Updating upstream code

The imports use squashed Git subtrees. The local proof-policy and CUDA
changes follow their imports in separate commits. The two Flock subtrees
serve CUDA and the Rust reference verifier respectively and have different pins.
The import commits carry the initial pins and upstream URLs.

From the repository root, update one dependency on a clean branch with
`git subtree pull --prefix=<directory> <url> <new-commit> --squash`.
Resolve conflicts in the local changes and rerun the checks in the implementation
README. When updating Flock Rust, check the World BitZ lockfile against
the vendored package dependencies.

Use these directory and repository pairs.

- [`cuda/bitz/reference/upstream`](bitz/reference/upstream/) uses [`https://github.com/worldfnd/BitZ`](https://github.com/worldfnd/BitZ).
- [`cuda/akita/reference/upstream`](akita/reference/upstream/) uses [`https://github.com/LayerZero-Labs/akita`](https://github.com/LayerZero-Labs/akita).
- [`cuda/bitz/vendor/flock-cuda`](bitz/vendor/flock-cuda/) uses [`https://github.com/succinctlabs/flock`](https://github.com/succinctlabs/flock).
- [`cuda/bitz/vendor/flock-rust`](bitz/vendor/flock-rust/) uses [`https://github.com/succinctlabs/flock`](https://github.com/succinctlabs/flock).

Keep the subtree merge commits reachable on the branch used for updates.
GitHub squash merging preserves the final files but drops the subtree import history.
