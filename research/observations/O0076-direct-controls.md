---
id: O0076
from: [I0220, I0222, O0072, O0073, E01890, E01891]
keywords: [signed Q10, direct bins, reciprocal evaluation, verification overhead, late count, paired reader, public replay]
---

# Computing both public reciprocal columns costs about 2.4 ms extra in the reader

On the 1,001-prediction prefix of [O0072](O0072-direct-bins.md), the same executable verified the paired and direct forms of the target-120 packet in [twelve alternating blocks](../../bench/akita-opening-chain/results/direct-bins/reader.csv) on the local Apple machine. Both paths included event collection. No other proof or compilation job ran during the rotation.

The sum of tree and terminal times was higher for the direct path in all twelve blocks. The paired median increase was 2.443 ms and the reciprocal calculation alone took a median 2.708 ms within that interval. The median process difference was −3.986 ms and ranged from −52.383 to +2.641 ms. This does not establish an overall verifier speedup. A faster reciprocal evaluation would directly address the observed local cost.

The [seven comparisons](../../bench/akita-opening-chain/results/direct-bins/difference.csv) include a 305,323-byte target-100 packet and a 305,607-byte target-120 packet with 56 overlap marks. Each removes 274 calls and 8,832 application bytes relative to its own paired control. The [reader](../../bench/akita-opening-chain/results/direct-bins/verified.csv) accepted all seven, checked 126 groups and rejected [58 changes](../../bench/akita-opening-chain/results/direct-bins/checks.csv). A [fresh producer](../../bench/akita-opening-chain/results/direct-bins/regenerated.csv) that transferred one count between bins before the late commitment kept the total fixed and failed at the weighted terminal.

The [recorded-response estimates](../../bench/akita-opening-chain/results/challenge-runs/rates.csv) for the direct target-120 packet and its overlap control both use 4,503 responses. With the fixed-error assumptions of [O0073](O0073-challenge-runs.md), the conditional ceilings for 100 bits are 8,658,887 and 8,134,105 extra queries respectively. The different peak prices matter even at equal response counts.
