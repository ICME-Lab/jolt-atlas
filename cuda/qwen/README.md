# Native Qwen3 CUDA prover components

The design is in [Qwen3 CUDA prover](../../specs/qwen3-cuda-prover.md).
This directory depends on the CUDA Akita field and transcript headers from
`cuda/akita` on the wip branch. Use `AKITA_DIR` if that directory lives
outside this checkout.

The product kernel takes a factored equality and emits the compressed v16
round evaluations. It can write the proof message, absorb its canonical
words, sample the challenge and update the claim within the finishing
kernel. A caller supplies the already bound transcript state. Base-field
columns become extension columns when folded. Folding uses separate input
and output storage so that CUDA blocks can read the old round independently.

The Shout kernel emits a 16-bin weighted histogram from one native index
per row. The caller issues it for each independent coefficient span used by
the lane relation. It ignores 255 as the native padding sentinel and marks
other invalid keys in a device flag that the caller initializes to zero.

```sh
make -C cuda/qwen host-check AKITA_DIR=/path/to/cuda/akita
make -C cuda/qwen device-check CUDA_ARCH=sm_103 AKITA_DIR=/path/to/cuda/akita
cuda/qwen/build/sm_103/round-device-check
```

The host check tests the arithmetic independently of CUDA. The device check
compares round samples, graph replay of column folding, and the sparse Shout
histograms with direct calculation. The model's full reductions, witness
producer, and grouped Akita carry still need to call these components.
