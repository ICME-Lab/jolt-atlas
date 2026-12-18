---
id: I0644
from: [I0001, I0443, I0457, I0468, I0478, I0521, I0523, I0539, I0601, I0608, I0610, I0640, O0235, O0306, O0313, O0315, O0347, F1114, F3126, F3197, F4016, F4090, F4091, F4099, F4104, F4105, F4387, E04617, E04618, E04619, E04620]
keywords: [Qwen3-4B-Instruct-2507, Qwen3.5-0.8B, SwiGLU, Q40, normalized input, single pair, residual lift, signed word, model opening]
---

# Does a wider residual permit one pair at full precision?

The [rank-one sweep](../observations/O0315-short-grid.md) found a large precision loss for one pair when a Q34 prefix left only 18 bits for the joint weights at a Q8 label. Instead, keep the Q8 direction, rounded SiLU at Q8 on a Q18 Gate input, and full Q12 Up and Down. Use the Q40 prefix directly. For Qwen3-4B-Instruct-2507 the Gate and Up weights include the learned post-attention gain. Apply the shift by one to that gain in Qwen3.5-0.8B. Assume real weights from pinned BF16 values and nearest integers with positive half ties. Compare against the two-face rule on the same input and reference output. Keep the exact table definition, including the two exteriors. Project each retained hidden channel through a single virtual product and preserve public signed high corrections in both the calculation and the opening.

## Prove only the required interval

Let h be the direction entering the FFN, with a positive stabilizer, n coordinates and scale k=256. Use the [squared-radius bound](I0608-squared-radius.md) to obtain its integer energy ceiling J. For each row w of the folded integer Gate or Up projection choose an integer b≥0 with J·‖w‖²<(b+1)². Then |w·h|≤b. Require |f(x)|≤floor((|x|+512)/1024) for every live Gate input. Apply these caps channelwise with absolute Down coefficients. Check every partial sum, the signed norm and each exceptional static weight. Bound the registered sum without relying on correlations from a particular text.

For the next direction, use the locally decoded integer x of the [existing certificate](../Akita/WideDirection.lean). Its source bound can be proved from the digits alone. A modular equation x=y+z with previous coordinate |y|<2^57 and independent |z|≤C lifts if C+2^58<p. Only after this step identify the exact new prefix with the semantics. No division by a random challenge or signed reduction of a large raw sum is required. The signed machine bound is a separate check. An attention contribution at Q34 can be rescaled by 64 to compare at the same prefix. The first embedding contribution at Q12 is multiplied by 2^28.

## Where the cost moves

For n=2560 and hidden width 9728 the [512-square geometry](../observations/O0313-cross-width.md) now matters. Test whether a single pair retains the previously inaccessible fine term at roughly four large Akita groups. The arithmetic itself is provisional. A larger output scale raises the normalization divisor, residual digits and moment sizes. It can also expose rare trajectories above the last valid scale. Compare local and propagated errors, normalization coverage, response quality and proof work on matched histories before deciding on the arithmetic. Keep attention and recurrent changes separate.
