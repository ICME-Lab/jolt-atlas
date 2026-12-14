---
id: I0092
from: [I0007, I0017, I0025, I0028, I0052, I0073, I0084, I0086, I0089, F0165, F0166, F0197]
keywords: [Q4, SiLU, gate projection, interval encoding, polynomial interpolation]
---

# Can we read the Q4 gate and SiLU from the same seven cells?

For this model’s [Q4 table](../../bench/qwen3_segment_input.py), consider D(x)=max(x,0)−SiLU(x). Direct comparison across the 513 table entries shows that D depends only on |x|. Including the model’s extrapolation rule gives the following intervals. They depend on rounding and scale.

|Index c|0|1|2|3|4|5|6|7|8|9|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Lower bound L|0|2|4|7|11|36|46|59|82|4096|
|Width W|1|1|2|3|24|9|12|22|0|0|
|Difference D|0|1|2|3|4|3|2|1|0|0|

Set s to 1 for negative inputs and write c=2k+j, k∈{0,…,4}, j∈{0,1}. Each of a,b ranges over 0…63 and takes two octal digits. Together with s,k,j this gives seven cells. Shift each digit down by 4 into Akita’s −4…3 range.

- For k<4, a+b=W and the magnitude is m=L+a. Encoding the distances to each endpoint in two digits enforces interval membership.
- For k=4, m=L+a+64b+js. The lower interval covers 82…4177 and the upper covers 4096+s…8191+s. Encodings need not be unique in the overlap because the decoded meaning is the same. This also covers the negative endpoint −8192.
- The input is (1−2s)m and the output is (1−s)m−D. Interpolate L, W, D with degree 4 in k and degree 1 in j. With T(k)=k(k−1)(k−2)(k−3)/24, the distance constraint is (1−T)(a+b)−W=0. The magnitude is L+a+T(64b+js). Input and output have degree at most 7.

See [integer conditions and totality](../Akita/Gate.lean). Sending the gate as a raw 14-bit value delegates computation to the verifier. Moving to seven cells avoids dynamic lookups but adds commitments and range checks.
