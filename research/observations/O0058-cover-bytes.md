---
id: O0058
from: [I0131, I0133, I0155, I0193, O0019]
keywords: [representative cover, vocabulary projection, tied embeddings, final rows, public bytes, long reply]
---

# The representative shortcut exposes two dense matrices

On the same 24-token prompt and 1,001 greedy choices, [scoresall](../../bench/akita-opening-chain/results/scoresall/compare.csv) produced 303,349 bytes for p1001 and 6,592,588 for pmax. The representative path checked full vocabulary rows for 693 positions. Its hints included 2,097,152 bytes of input rows and its state included 4,194,304 bytes of final normalized coordinates. Together they account for 6,291,456 bytes. The [earlier linked projection](../intents/I0155-embedding-link.md) already removed the first matrix on the ordinary path. Here the reader still used both to evaluate all known scores and the distances to representatives.

The [fixed registration](../../bench/akita-opening-chain/results/scoresall/sizes.csv) was also larger for pmax, at 585,625 versus 433,689 bytes, owing to registered vocabulary norm buckets. These are raw counts before any reversible compression. The two runs share the Q10 computation but use distinct Akita schedules and registrations. These observations do not compare wall times.
