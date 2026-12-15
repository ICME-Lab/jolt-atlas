---
id: O0071
from: [I0207, I0210, I0215, I0216, I0218, F1468, F1469, F1470, F1474, F1482, O0069]
keywords: [Q10, full request, two points, independent comparisons, public replay, Akita, application work, paired checkpoint]
---

# The two-point proof reached the public reader with no application nonces at target 120

The first [paired request](../../bench/akita-opening-chain/results/two-point-request/compare.csv) covered 28 layers of signed Q10, 448 attention heads, 57 residual stages and 1,001 predictions from 151,936 candidates. The verifier read 13 public files and checked six Akita groups in one opening. The w1g1-twin-120 packet has 314,161 bytes, including the 76,145-byte opening. The [application trace](../../bench/akita-opening-chain/results/two-point-request/work.csv) has 4,898 challenge calls and 5,444 extension elements. Two depth-16 public-side fraction reductions account for 274 calls and 8,832 bytes. The two early and late comparison draws require zero work bits under the independent-pair hypothesis.

A fresh [public replay](../../bench/akita-opening-chain/results/two-point-request/verified.csv) included 18 point, evaluation and order controls. All [27 further changes](../../bench/akita-opening-chain/results/two-point-request/checks.csv) were rejected. These include changing each half of each paired root message. Changing an absorbed message also changes the later transcript, so this test alone cannot show that both comparisons are necessary.

The local Apple M3 Pro trial used four Rayon workers, a Metal producer and a plain reader. It took 87.44 s at a 9,646,235,520-byte peak footprint. The maximum arose near the residual restoration of 2²⁹ factors, with the source words held only once. This is a local diagnostic. The [query estimates](../../bench/akita-opening-chain/results/two-point-request/rates.csv) use the per-call ideal model, include separate PCS and codec allowances and exclude extraction, concrete commitments and sponge security.

## Work sweep

All six ordinary targets and the 56-mark sparse-gap control verified from the [archive](../../bench/akita-opening-chain/results/two-point-request/public.csv). The 126 group controls and 54 further changes rejected. The -twingt control has one extra challenge. At targets 120, 124, 126, 127 and 128 the expected application trials were 0, 10, 272, 9,768 and 19,958. The realized trials were 0, 9, 287, 9,745 and 19,691. The independent PCS term adds 18,944 expected trials. The recorded packet lengths were 314,161, 314,127, 314,308, 318,876 and 319,135 bytes. Application payload excluding work is constant and the Akita opening length varies.

Under the per-call hypothesis, the largest additional query counts compatible with the conditional 100-bit line are 8,388,277, 20,648,071, 76,692,967, 153,388,671 and 268,432,674. The last is still below 2²⁸. These calculations charge each response separately. The 120 case has 4,776 contiguous challenge runs between application records. Some run lengths reach 30 or 61. The effect of these boundaries needs a distinct analysis.
