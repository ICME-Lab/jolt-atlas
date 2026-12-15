---
id: I0217
from: [I0001, I0167, I0175, I0198, I0199, I0200, I0201, I0203, I0210, I0214, I0216, F0986, F1316, F1318, O0052, O0055, O0067]
keywords: [CUDA, count forest, root interpolation, weighted sumcheck, transcript, checkpoint, retention, shared leaf, paired shifts]
---

# What does a whole count forest cost with a resident transcript?

Follow the [single-level experiment](I0200-cuda-leaves.md) and [the upward pass](I0214-count-levels.md). Generate all 32 roots per panel and their full sixteen-level descent. Use a separate ordinary reader to check both root order and the terminal bit-table evaluation. Compare the actual proof bytes against a host writer. Use [the existing weighted transcript](I0201-direct-edges.md) throughout, including the reduced interior endpoint and the last fresh line. Separate graph creation, synchronization, logical scratch and persistent storage. Use deterministic synthetic histograms at actual p1001 masses. No live model, reference transcript, target claim or prover answer is an input to the accelerator.

Try direct recomputation for missing levels, including the largest interval at sixteen panels. Compare materialized short leaves. Test [two-point interpolation](I0216-two-points.md) with one final level. Keep the two independent public shifts and root vectors visible in the diagnostics. Compare correct device arithmetic with unauthenticated inputs separately from a whole joint Akita proof.
