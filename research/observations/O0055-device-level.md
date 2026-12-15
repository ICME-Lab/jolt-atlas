---
id: O0055
from: [I0200, F1310, F1312, F1313, F1315, O0051, O0052]
keywords: [CUDA, Hopper, Fiat-Shamir, Keccak, weighted sumcheck, product tree, CUDA Graphs, independent verification]
---

# The faster short grid depended on the size of a complete scalar level

On one H100 80GB HBM3 the GPU produced [14 transcripts](../../bench/akita-opening-chain/results/cuda-leaves/checks.csv) from public synthetic words, ordered previous endpoints and session inputs. All four launch plans agreed. The [Rust check](../../bench/akita-opening-chain/results/cuda-leaves/verification.csv) matched the ordinary prover, replayed each challenge, evaluated both columns on the original words and rejected 1,117 changes. For 17 modifications, a product equation alone could not distinguish the altered children. Reversing unequal children or changing one child next to a zero keeps their product unchanged.

In [12 balanced blocks](../../bench/akita-opening-chain/results/cuda-leaves/samples.csv) at 2²⁸ words, three initial rounds in one grid beat two and an extra short scan in every block. The GPU medians were 4.876 and 4.918 ms respectively. At 2²² words the order reversed in every block, with 677 and 666 μs. The [weighted sum](../../bench/akita-opening-chain/results/cuda-leaves/mix.csv) over the eleven scalar calls was 26.615 and 26.298 ms respectively. Leaving the final small rounds separate took 26.994 ms and launching the three-round plan eagerly took 26.946 ms. These are sums of medians of isolated levels. There is no full inference timing here.

At 8,192 words, even the smaller replay took 353 μs for thirteen ordered draws. This suggests measuring a run with the same packet and a different device permutation schedule. Timers start after preparing inputs, old-coordinate equality factors, inverses and any graph. [Method and exclusions](../../bench/akita-opening-chain/research/cuda-leaves/README.md).
