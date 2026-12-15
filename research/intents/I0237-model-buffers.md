---
id: I0237
from: [I0001, I0031, I0230, I0234, I0235, I0236, O0085, O0086, E01988]
keywords: [host memory, CUDA streams, compressed weights, page-locked transfers, H100, registered model, double buffering]
---

# Can one compressed copy feed the online model scans without stalling each transform?

[O0086](../observations/O0086-compressed-source.md) measured the complete calibration but only the first 320 registration transforms. Separate their earlier 2.68 GB/s combined rate from transfer bandwidth. Test [page-locked transfers on another stream](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html) with bounded staging, following the [CUDA transfer guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation). Registering 232 GB of host pages or materializing a second full copy would be expensive. Limit staging to two compressed polynomial buffers and a small number of host windows. Compare a direct pageable upload against copying through staging on the same byte ranges, charging the CPU copy and synchronization. Check the destination bytes. Use events to distinguish stream intervals from host wall time.

Before a host window is reused, its last copy must have completed. Before overwriting a device buffer, the transfer stream must wait for its last decoder. The compute stream waits for all incoming runs. The restored natural tensors and padded W13 representation must retain the checks used in the earlier experiment. Include any effect on residency of the proof buffers.

Schedule receivers over all five file ranges with one total bound on parallel transfers. A receiver finishing a shard early should be able to fill another. Only publish contiguous prefixes to the in-place conversion after hashing them in order. Preserve all five final digests. Account separately for the one-time network and conversion, fixed registration, production of the actual projected inputs, both online compressed passes and public verification. Small transfer controls and the earlier partial run cannot isolate a change in end-to-end performance.
