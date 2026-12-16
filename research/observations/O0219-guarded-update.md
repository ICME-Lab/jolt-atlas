---
id: O0219
from: [I0471, I0478, I0479, I0481, I0503, I0504, I0505, I0507, I0508, F3275, F3406, F3410, F3414, F3424, F3426, F3427, F3428, F3429, O0195, O0215, O0216, O0217, E03584, E03589, E03590]
keywords: [virtual V/O, Q12, projected states, normalizer output, disjoint support, signed margin, energy guard]
---

# A common state test covered all isolated virtual V/O outputs

Repeat the [ordered experiment](O0215-ordered-filter.md) on the same 28 frozen p1001 layer inputs with Q12 V/O, 16 or 17 mass bits and final divisor 2⁴⁰. The [recomputed hashes](../../bench/akita-opening-chain/results/guarded-update/layers.csv) of all 29360128 next-state low words match. On 25 of 28672 edges, the initial sum of integer radii exceeds the original step budget and the layer's relaxed modular budget. The largest sum is 16832326. On every affected edge checking one selected column leaves at most 2985832. With both endpoints that adds 100 bytes of signed lows under the public high and energy convention. There are no dense fallbacks here.

For each m take three draws of the [disjoint projection](O0216-block-filter.md) for each of three panels. The next panel covers X′, the pair covers X and X′, the joint panel adds the incoming Y. All 72 [projections](../../bench/akita-opening-chain/results/guarded-update/projections.csv) pass K=62947326 and their independent transpose. Only 20 pass the signed 24-bit variant. Worst peaks over the three draws follow.

| Panel | m | Signed additions | Weight additions | Reply bytes | Endpoint bytes | Peak |
|---|---:|---:|---:|---:|---:|---:|
| Next | 8 | 243268480 | 29884408 | 4096 | 50 | 20950486 |
| Next | 128 | 312456704 | 2367478 | 65536 | 50 | 7541786 |
| Pair | 128 | 606057984 | 4661238 | 65536 | 100 | 8588751 |
| Joint | 8 | 713030528 | 88604664 | 4096 | 100 | 44751829 |
| Joint | 64 | 815782784 | 12566519 | 32768 | 100 | 13349290 |
| Joint | 128 | 899659264 | 6954998 | 65536 | 100 | 10460900 |
| Joint | 1024 | 1098752000 | 1052660 | 524288 | 100 | 9765067 |

The next panel assumes checked incoming endpoints. The earlier ordered next-only m=64 passing example needed 262144 reply bytes. The [new implication](../intents/I0508-guarded-update.md) uses the public high constraints and the existing full energies instead of the ordered cap. A smaller m makes support generation and row weights expensive. For example the joint m=8 charges 1420296192 uniform bits including signs, versus 88768512 at m=128.

The [test driver](../../bench/akita-opening-chain/research/guarded-update/README.md) does not propagate these outputs between layers. The actual incoming normalizer used canonical inputs. The joint test does not certify canonical splits, bind an Akita source, verify a complete inference proof, price disclosure or establish a probability of fitting. A true input outside the screen needs an exact fallback.
