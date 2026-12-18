---
id: I0758
from: [I0371, I0438, I0753, I0754, I0755, I0756, F0794, F0920, F1140, F2556, F2560, F2562, F5600, F5611, F5613, O0405, E05355, E05356]
keywords: [multiplicity, physical query, private class, cut mask, block transpose, virtual repetition, sparse attention]
---

# Which axis should repeat in a sparse query table?

Take the nonempty lists of keys at one query and one pair of coefficients. Call these lists runs. The key array supplies one address per record. The query, tile and label arrays are constant on a run. A sumcheck still needs the actual key factors at each record. Only the linear terminal reads of the repeated factors can use the following contractions.

## Two orders with the same dense aggregate

1. Split each run into distinct binary lengths t. In decreasing t order emit a constant query block of length t. Only the numbers of blocks at each length are needed to define the order. The query address is read once per block. Its low bits sum out.
2. Collect runs of the same multiplicity t. Split the number of runs into distinct powers of two. A block of p such runs emits the first key of each of the p runs, then the second key of each, through key t. Order these blocks by decreasing p with a public tie break. In the expanded order there are t copies of the query block and t distinct key blocks. In the physical order there is just one query block. [I0371](I0371-aligned-runs.md) aligns both starts modulo p. The same layout also works inside each multiplicity class viewed in isolation. Only the histogram of run lengths is public. This gives one query address per nonempty run.

The second layout charges one count per possible multiplicity, up to the full square width. Intermediate layouts combine the lowest d length bits into one residual when nonzero, then keep a separate class for each higher binary length. Select d from the public parameters or bind it before testing. Measure both reads and communication.

## A local alphabet for each multiplicity

If the honest row has mass budget U, no chunk of length t can have current mass above floor(U/t). Use the two registered coefficients (current and predecessor) directly, or store the current mass and sort by the increment, or sort by both labels. Use nested private cuts for the increment or the restricted alphabet respectively. Preserve zero-length classes. A 16-bit signed word after a public offset can carry an honest mass in [0,32769]. Every representation need only define fixed base-field vectors before testing the aggregate. If the encoding is chosen by class size the choice can be public and deterministic.

Within a class, order the groups of p different runs by decreasing p and partition a sorted coefficient list into these consecutive lengths. Each such block starts at a multiple of p within the list even if other classes interleave in the global physical order. Evaluate each private cut at the virtual low point followed by the Boolean high address of the block within its class. Multiply by the virtual high interval weight. This takes account of untrusted digits even on a final incomplete class, without extending the live prefix to a padded set of records. Account for the additional private cut reduction and the public schedule evaluation. A cost in short words by itself says little about GPU time.
