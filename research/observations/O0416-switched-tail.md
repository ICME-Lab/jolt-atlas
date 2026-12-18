---
id: O0416
from: [I0184, I0278, I0502, I0774, I0775, F5789, F5791, F5797, F5798, O0411, O0414, O0415, E05480, E05482, E05483]
keywords: [switched tail, rotary energy, Q8 phase, logical inputs, final queries, common mass, extended context]
---

# The address and center charges reverse the short-history comparison

Use the [O0414 archive](O0414-odd-samples.md) of final 4B queries from every eighth layer-head index, 144 per length. The registration pins maximum absolute query and key gains 3585 and 3584. The Q8 phase table reconstructed with the [O0411](O0411-paired-forest.md) rule matches the SHA-256 digest of the actual 16384-step file in [run122](../../bench/akita-opening-chain/results/qwen3-4b/run122/inputs.sha256). Its maximum squared phase length is 65897. The 1024-step prefix gives 65889. These pass the hypotheses on constants for the smaller [rotary radius](../intents/I0775-rotary-energy.md).

Use T=17231 so both labels vanish on omitted keys. Group the prior keys in consecutive blocks. Leave the terminal fragment, including the diagonal, explicit. Use the first passing integer center of I0502 when c≤56919 and 0≤w<65536. Otherwise put all B gaps and the block address into the list. Reconstruct both [switched identities](../intents/I0774-switched-tail.md) from reversed address order with additive scatter. Check both identities on every block. Doubling a real record violates the first identity.

Each direct gap costs 17 bits, each addressed record an additional 32 bits and every complete block 32 bits for c and w even when explicit. The reference is 17 bits per causal site. The comparison omits addresses for the fixed terminal fragment and assumes separately range-checked centers. The 32-bit charge is a local block index, requiring known partitions on large inputs. For width eight the fragment has eight entries per sampled query.

| Tokens | Complete blocks | Covered | Explicit records | Remaining gaps | Charged bits | Reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 18288 | 4714 | 13574 | 109744 | 2885232 | −15.098% |
| 4096 | 73584 | 45213 | 28371 | 228120 | 7140600 | 28.786% |
| 8192 | 147312 | 103759 | 43553 | 349576 | 12050472 | 39.910% |
| 16384 | 294768 | 229106 | 65662 | 526448 | 20483376 | 48.929% |

Among widths 4, 8, 16, 32 and 64, none improves the 1024 sample and eight saves the most at all longer lengths. No first passing center exceeds 56919. At width eight, 0, 115, 623 and 2133 otherwise successful blocks need a wider slack. Requiring c<32768 as well leaves 4714, 45213, 103725 and 228821 covered blocks.

These are logical source sizes on final queries. Earlier causal rows see shorter histories. The current GPU product generates gaps as needed and does not commit a dense 17-bit array. Actual savings depend on the table protocol, the extra score products, scatter linkage, padding and openings. The counts give no timing, allocation or proof-size result.

Reproduce the [counts](../../bench/akita-opening-chain/results/qwen3-4b/odd/switched.csv) with [switched.py](../../bench/akita-opening-chain/research/qwen3-4b/switched.py) and NumPy.

```sh
data=bench/akita-opening-chain/results/qwen3-4b
python3 -B bench/akita-opening-chain/research/qwen3-4b/switched.py "$data" qwen3-4b-proof/demo/device.reg /tmp/switched.csv
cmp /tmp/switched.csv "$data/odd/switched.csv"
```
