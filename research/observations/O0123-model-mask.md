---
id: O0123
from: [I0311, O0122, E02480, E02483]
keywords: [Qwen3-0.6B, Maverick, signed product, Akita, model opening, registration, image disclosure, first witness length]
---

# An isolated common-point product reduced the first witness count on only the larger layout

Use the [archived input shapes and catalog recipe](../../bench/akita-opening-chain/research/model-mask/README.md). The Qwen3-0.6B Q10 layout takes 36 polynomials of size 2²⁴ and absolute weights at most 1264. The Maverick W13 comparison takes 373 polynomials of size 2³⁰ and absolute weights at most 4096. The baseline has a single signed group in each case. Separate the registered image and the two-component product into two standalone groups. All 19 [distinct catalog calls](../../bench/akita-opening-chain/results/model-mask/catalog.csv) validated. The [padded storage filter](../../bench/akita-opening-chain/results/model-mask/budget.csv) excluded two of the six Q10 candidates.

Take the smallest combined first witness length in each set of [surviving pairs](../../bench/akita-opening-chain/results/model-mask/pair.csv).

| Layout | Pairs | m | b | d, e, R | Direct first | Combined first | Combined source bytes | Extra image bytes |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Q10 | 4 | 256 | 13 | 4, 18, 32 | 31,537,536 | 35,093,504 | 603,979,776 | 2,359,296 |
| W13 | 6 | 2048 | 3 | 9, 41, 64 | 907,175,040 | 403,229,952 | 75,094,818,816 | 24,444,928 |

For W13, the source digit count fell from 400,505,700,352 to 50,063,212,544. The recursive count fell only from 25,696,768 to 23,876,992. Estimated proof payload plus the extra disclosure rose from 83,268 to 24,606,546 bytes. The naive product count was 295,573,206,859,776. Evaluating the two digit polynomials at d+e−1 points would still take 39,249,558,634,496 point products before any conversion costs. The W13 m=512 alternative has 493,338,880 first entries with 92,116,311,080,960 naive products and the same disclosure.

These are separate units. None is a wall time. The calculation omits the reduction transcript and assumes the relevant image action, field encoding, point order and conditional binding all compose. It leaves inference weights in place. The two layouts are different in both range and size. This experiment cannot attribute the change to architecture. It suggests avoiding a full digit convolution on every weight and reducing how many images need disclosure.
