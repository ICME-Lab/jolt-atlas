# Reproduce the Qwen CUDA build from a checkout

The 0.6B and 4B proof builds must resolve their CUDA inputs from tracked files even in a source export without Git metadata. Keep the existing patch order and the Run 122 CUDA inputs byte-for-byte. Use the original subset under qwen3-proof/device to avoid a collision with cuda/akita on wip. Keep generated plans and model weights out of Git. CPU verification and the pre-staged archive must remain usable without the CUDA toolkit. Network access for public dependencies and the model checkpoint is expected on first use.
