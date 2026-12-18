---
id: O0415
from: [I0098, I0278, I0502, I0767, F1884, F1885, F1889, F1890, F3394, F5706, O0117, O0212, O0393, O0414, E05456, E05457]
keywords: [triangular margin, common mass, causal attention, zero tail, dyadic blocks, integer slack, final queries]
---

# Triangular coverage grows with history on the saved 4B sample

Use the 576 sampled final queries of [O0414](O0414-odd-samples.md). Group consecutive keys in aligned powers of two. In the both-label control mark every gap below 17231 explicit. In the odd case mark all gaps below 17230 plus the minimum number of gap-17230 records required by the preceding sum, breaking ties by key. Subtract the respective thresholds from each gap to get d. The certificate requires every omitted site to have d≥0.

Test the [I0502](../intents/I0502-mass-tail.md) margin at its maximizing integer and find the first nonnegative passing center by integer bisection. Charge one 16-bit word for each center and each slack, adding another if it exceeds 65535. Compare against one unit per omitted site, as an arithmetic screening convention. A dyadic tree selects the larger saving of a passing parent and its two children, with zero gain available at singleton leaves. A separate fixed-width calculation counts all passing blocks. The table below is for the odd rule with no holes.

| Length | All sites | Selected blocks | Omitted sites | Words | Net units / all sites | Width 8 net / all sites |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 147456 | 12784 | 72868 | 25568 | 32.08% | 19.20% |
| 4096 | 589824 | 60502 | 473328 | 121111 | 59.72% | 46.10% |
| 8192 | 1179648 | 114385 | 1015720 | 229407 | 66.66% | 53.04% |
| 16384 | 2359296 | 214458 | 2143260 | 430952 | 72.58% | 58.72% |

At 16384 the 214458 centers all fit in one word and 2036 slacks need a second. Width eight gives the largest fixed-width net at that length. The [full counts](../../bench/akita-opening-chain/results/qwen3-4b/odd/margin.csv) include the both-label control and a more permissive calculation with explicit sites removed from each block before checking its moments. Giving those holes away for free raises the final dyadic gain from 1712308 to 1767649 units. The both-label aligned gain is 1712360, slightly above the odd result. Changing the threshold contributes very little.

These units omit the cost of a map, proving distinct holes, the score-square sumcheck, the range checks, the field lift and all opening costs. The paired product generates most scores on demand, so the net count cannot be read as physical memory saved. The final query sees the longest history in its run. Earlier queries, other prompts and other models can give very different results.

Run the [screen](../../bench/akita-opening-chain/research/qwen3-4b/odd_margin.py) from the repository root with NumPy installed.

```sh
data=bench/akita-opening-chain/results/qwen3-4b
python3 -B bench/akita-opening-chain/research/qwen3-4b/odd_margin.py "$data" qwen3-4b-proof/demo/device.reg /tmp/margin.csv
cmp /tmp/margin.csv "$data/odd/margin.csv"
```
