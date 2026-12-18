---
id: O0367
from: [I0684, I0692, I0694, I0695, F4872, F4873, F4878, F4879, F4885, F4891, E04845, E04903, E04904, E04905]
keywords: [synthetic coordinates, boundary count, signed half ties, exact shifted range, balanced rounding, disclosure bits]
---

# How often did the high word leave the ordinary range?

Run `python3 -B analysis/transfer/shift_cell.py` in the research directory. The [integer check](../analysis/transfer/shift_cell.py) has no model input. Its distributions and scales are test conditions.

For 1≤q≤7, 4q≤p≤12q, h from −3 to 3, u from −6 to 6 and B from 1 to 3, compare the signed nearest answer with the translated interval of length four. Use nearest c and the original low range [−2,2). All four translated lows gave h in each of 63,063 cases. Of the 252,252 original lows, exactly 94,242 gave h. Membership agreed at each low, including 2,396 accepted lower ties and 2,211 excluded upper ties. Only the valid part of the original interval has to survive translation.

## A fixed scale and three controls

Draw 512 independent vectors of length 1024 using Python's Random with seed 4879 and inclusive uniform integer coordinates between −10¹² and 10¹². Multiply each by 8192·760000000, divide by its original Euclidean norm rounded down and round the coordinates to nearest with upward ties. Starting at the first integer strictly above the real RMS divisor, alternate nearest directions and their ratios until the equality holds. Check the resulting ratio exactly. For the high words start with adjacent choices minimizing each weighted term and move in index order when the weighted discrepancy does not grow. Use the [packet alphabets](../intents/I0695-shift-cell.md). Do not optimize the directory.

| Positions in one row | Rows with this many high exceptions | Rows moving this many low starts |
|---:|---:|---:|
| 0 | 420 | 439 |
| 1 | 83 | 69 |
| 2 | 6 | 3 |
| 3 | 2 | 0 |
| 5 | 1 | 1 |

The 512 rows had no half ties. The largest absolute moment was 207 and 30 moments were zero. The example directory uses 8,706 bits across the rows before packing, excluding all other contributions. A high exception can leave the original low start unchanged.

At B=11600, K=32774 and c=2BK repeat a pair 512 times. Use X=c h−c/2 with h=(256,−256), then the two strict pairs of [I0694](../intents/I0694-symmetric-price.md). Each control has 1,024 high exceptions, 1,024 moved starts and zero moment under this author. The first has 1,024 lower ties and the others have none. These results describe a specific presentation of the witness. They give no lower bound on communication for a different representation and no estimate of exception rates in a trained network.
