---
id: I0234
from: [I0001, I0225, I0228, I0230, I0233, O0082, O0084, O0085, F1566, F1567, F1579, E01964, E01965]
keywords: [Maverick, GGUF, integer conversion, weight commitment, registration, model opening, compressed source, H100]
---

# Can a single compressed copy serve registration, inference and a fresh Akita challenge?

The [synthetic proof](../observations/O0085-model-opening.md) bypasses loading real weights. Use the [same source](../observations/O0082-maverick-routes.md) as the public 24-request replay. Validate all shard hashes and reconstruct the canonical digest of the 434 integer tensors. Keep the separate embedding outside the W13 commitment. Authenticate the remaining 433 as one model.

Apply the [exact format](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#11-the-weights) to each 256-value block. Preserve the binary32 multiplication by the column gain, select a shared exponent for the whole tensor and round to nearest even. Compare the restore path against the [pinned PyTorch rule](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/integrations/vllm/integer_model/integer_model/block_weights.py). Store consecutive bytes by row piece, expert, group of 1,024 inputs, output row and group of 256 inputs. A group of 1,024 inputs over one row piece is a slab. The last partial piece needs only its actual rows. A full polynomial can then upload consecutive slab runs. For inference invert the same permutation within the tensor. A digest of the restored integers tests the composition with conversion.

Charge every GPU transfer within the registration, inference and two opening scans. Separate preparation, network, reusable registration and public verification. Include transient buffers in the memory measurements. The verifier still needs an independently trusted pin corresponding to the intended model. A correct opening alone cannot show that the pinned model was generated honestly, or that attention, routing or individual rounding steps were correct.
