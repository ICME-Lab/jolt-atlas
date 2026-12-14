---
id: I0089
from: [I0008, I0031, I0038, I0081, I0083, I0084, I0086, I0088, F0187, F0200, F0201, F0210]
keywords: [batched verification, causal inference, vocabulary projection, communication cost, KV cache]
---

# What costs remain when processing an entire generated response at once?

In the [experiment](../../bench/akita-opening-chain/research/qwen-fold/README.md), let T=P+R−1 count inference rows and R count predictions. We measured [verification file sizes](../../bench/akita-opening-chain/results/qwen3-fold/summary.csv). Product counts and long-context projections are [calculations from row counts](../../bench/akita-opening-chain/results/qwen3-fold/response.csv), with no timing measurements.

## Comparing the same response

For four English tokens, each of the four separate proofs included all preceding outputs in its public prompt. Checking that the prefixes concatenate correctly gives the verifier the same claim. The number of rows computed across all layers drops from 4+5+6+7 to 7. Ordinary generation with a KV cache already uses seven rows.

|Quantity|Sum of four separate proofs|Four positions batched|Last position only|
|---|---:|---:|---:|
|Products for model body projections|9,688,842,240|3,082,813,440|3,082,813,440|
|Products for vocabulary projection|622,329,856|622,329,856|155,582,464|
|Active digit cells|39,555,072|16,330,752|12,211,200|
|Commitment, reduction and opening bytes|323,147|80,684|80,879|
|Auxiliary bytes|15,239,272|4,848,820|4,848,808|
|Total proof bytes|15,562,419|4,929,504|4,929,687|

Batching four cases still requires the full vocabulary computation. Processing the registered weight bundle and opening it drops from four times to once. This implementation recreates private handles each time. Doing so in the same read as row contraction saves one reread of files totaling 1,275,068,416 bytes across 38 groups. Akita’s internal weight accesses and additional reads of vocabulary groups containing input IDs remain.

The batch communicates almost as much as the last position alone because adding 12 bytes for three winners still fits within the 2²⁴ digit capacity and the opening happened to shrink by 195 bytes. The final proof alone cannot establish correctness at the preceding three positions. A design allowing multiple proofs to reference the same intermediates could eliminate duplicate auxiliary values up front.

## Longer contexts

- The required digit count is 1024(1512T+1341R). Each layer uses 9·4+3·6=54 planes, and each of 149 vocabulary tiles uses nine planes. Sending rounded values requires at least 2(28·12288+1024)T+4R bytes for auxiliary values alone. This grows further as more values exceed 16 bits.
- At T=1,024 and R=128, digits occupy 1,761,214,464 cells and auxiliary values require at least 706,740,736 bytes. We have yet to run this case. The current verifier would compute about 60.2 billion QK products plus AV and nonlinear operations. The crucial issue is how to handle intermediates, which dominated communication in the short experiment.
- To move toward verification that does not scale linearly with length, separate values that can reduce to proofs of linear forms actually read by the next layer from those requiring verification of normalization, activation and Softmax relations themselves. Simply committing intermediates shifts costs to digit counts, openings and subsequent reads.
